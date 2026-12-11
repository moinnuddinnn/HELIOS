"""Train and compare advanced scheduling policies on paired scenarios."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from helios.rl.dqn import DQNAgent
from helios.rl.rewards import scheduling_score
from helios.rl.scenarios_v2 import ScenarioEnv, load_trace, scenario
from helios.rl.v2 import AdvancedAgent
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation


def episode(
    env,
    agent,
    machines,
    jobs,
    seed,
    *,
    training=False,
    demonstration=False,
    epsilon=0.0,
    beta=0.4,
    imitation=0.0,
):
    state, info = env.reset_scenario(machines, jobs, seed)
    done = False
    steps = 0
    losses = []
    while not done:
        mask = info["action_mask"]
        expert = env.expert_action() if training else None
        action = expert if demonstration else agent.select_action(state, mask, epsilon)
        next_state, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated
        if training:
            agent.remember(
                state,
                mask,
                action,
                reward,
                next_state,
                done,
                next_info["action_mask"],
                expert,
            )
            if steps % 4 == 0:
                loss = agent.learn(
                    beta=beta, imitation=imitation, pretrain=demonstration
                )
                if loss is not None:
                    losses.append(loss)
        state, info = next_state, next_info
        steps += 1
    result = env.result
    row = {
        **result.metrics(),
        "reward": scheduling_score(result.attempts, result.jobs),
        "mean_loss": mean(losses) if losses else None,
        "decisions": steps,
    }
    env.close()
    return row


def summarize(rows):
    summary = []
    for scenario_name in sorted({row["scenario"] for row in rows}):
        for policy in sorted(
            {row["policy"] for row in rows if row["scenario"] == scenario_name}
        ):
            runs = [
                row
                for row in rows
                if row["scenario"] == scenario_name and row["policy"] == policy
            ]
            summary.append(
                {
                    "scenario": scenario_name,
                    "policy": policy,
                    "runs": len(runs),
                    **{
                        f"mean_{key}": mean(row[key] for row in runs)
                        for key in (
                            "reward",
                            "energy_kwh",
                            "emissions_grams",
                            "completion_rate",
                            "deadline_success_rate",
                            "mean_response_seconds",
                        )
                    },
                }
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--demo-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--eval-seeds", type=int, nargs="+", default=[3141, 3142, 3143, 3144, 3145]
    )
    parser.add_argument("--eval-jobs", type=int, default=200)
    parser.add_argument(
        "--trace", type=Path, default=Path("datasets/processed/alibaba.csv")
    )
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument(
        "--legacy-model", type=Path, default=Path("experiments/models/dqn.pt")
    )
    parser.add_argument("--no-legacy", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/dqn_v2_evaluation.json"),
    )
    parser.add_argument(
        "--model", type=Path, default=Path("experiments/models/dqn_v2.pt")
    )
    args = parser.parse_args()
    if (
        min(args.workers, args.jobs, args.episodes, args.eval_jobs) < 1
        or args.demo_episodes < 0
    ):
        parser.error("Invalid experiment sizes")
    if len(set(args.eval_seeds)) != len(args.eval_seeds) or set(
        range(args.seed, args.seed + args.episodes + args.demo_episodes)
    ) & set(args.eval_seeds):
        parser.error("Evaluation seeds must be distinct and outside training seeds")
    torch.set_num_threads(1)
    trace, trace_hash = (None, None) if args.no_trace else load_trace(args.trace)
    if trace is not None:
        if args.eval_jobs < 2 or len(trace) < len(args.eval_seeds) * args.eval_jobs:
            parser.error("Trace too short for nonoverlapping evaluation windows")
        for i in range(len(args.eval_seeds)):
            window = trace[i * args.eval_jobs : (i + 1) * args.eval_jobs]
            if window[-1] <= window[0]:
                parser.error("Trace evaluation window has zero arrival span")
    legacy = None
    if not args.no_legacy:
        checkpoint = torch.load(
            args.legacy_model, map_location="cpu", weights_only=True
        )
        if int(checkpoint["worker_count"]) != args.workers:
            parser.error("Legacy worker count mismatch; use --no-legacy for pilot")
        legacy = DQNAgent(
            int(checkpoint["observation_size"]), int(checkpoint["action_count"])
        )
        legacy.online.load_state_dict(checkpoint["model_state_dict"])
        legacy.online.eval()
    agent = AdvancedAgent(args.workers, args.seed)
    env = ScenarioEnv(
        worker_count=args.workers, job_count=args.jobs, simulate_failures=True
    )
    history = []
    for i in range(args.demo_episodes + args.episodes):
        demo = i < args.demo_episodes
        progress = max(0, i - args.demo_episodes) / max(1, args.episodes - 1)
        gap = 20.0 if demo or progress < 1 / 3 else (10.0 if progress < 2 / 3 else 5.0)
        seed = args.seed + i
        workers, workloads = scenario(args.workers, args.jobs, seed, gap)
        epsilon = 0.0 if demo else max(0.05, 0.6 * (1 - progress))
        row = episode(
            env,
            agent,
            workers,
            workloads,
            seed,
            training=True,
            demonstration=demo,
            epsilon=epsilon,
            beta=0.4 + 0.6 * progress,
            imitation=0.5 * (1 - progress) + 0.05,
        )
        history.append(
            {
                **row,
                "episode": i + 1,
                "phase": "imitation" if demo else "reinforcement",
                "seed": seed,
                "mean_gap_seconds": gap,
                "epsilon": epsilon,
            }
        )
        print(
            f"Episode {i + 1}/{args.demo_episodes + args.episodes} | {'BC' if demo else 'RL'} | gap={gap} | reward={row['reward']:.2f} | completed={row['completed']}",
            flush=True,
        )
    agent.online.eval()
    rows = []
    for index, seed in enumerate(args.eval_seeds):
        scenarios = [("normal", 20.0, None), ("congested", 5.0, None)]
        if trace is not None:
            scenarios.append(
                (
                    "alibaba_arrivals",
                    5.0,
                    trace[index * args.eval_jobs : (index + 1) * args.eval_jobs],
                )
            )
        for name, gap, window in scenarios:
            workers, workloads = scenario(
                args.workers, args.eval_jobs, seed, gap, window
            )
            meta = {
                "scenario": name,
                "seed": seed,
                "data_origin": "TRACE_INFORMED_SIMULATION"
                if window is not None
                else "SYNTHETIC_SIMULATION",
                "mean_gap_seconds": gap,
                "trace_start_row": index * args.eval_jobs
                if window is not None
                else None,
            }
            for policy in Policy:
                result = run_simulation(
                    workers, workloads, policy=policy, seed=seed, simulate_failures=True
                )
                rows.append(
                    {
                        **result.metrics(),
                        **meta,
                        "reward": scheduling_score(result.attempts, result.jobs),
                    }
                )
            for label, model in [("dqn_v1", legacy), ("dqn_v2", agent)]:
                if model is not None:
                    rows.append(
                        {
                            **episode(env, model, workers, workloads, seed),
                            **meta,
                            "policy": label,
                        }
                    )
            print(f"Evaluated {name}, seed={seed}", flush=True)
    summary = summarize(rows)
    for row in summary:
        print(
            f"{row['scenario']:18s} {row['policy']:12s} reward={row['mean_reward']:9.2f} completion={row['mean_completion_rate']:.3f} energy={row['mean_energy_kwh']:.5f}"
        )
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema_version": 2,
            "worker_count": int(args.workers),
            "model_state_dict": agent.online.state_dict(),
        },
        args.model,
    )
    report = {
        "schema_version": 2,
        "algorithm": "shared-worker dueling Double DQN + prioritized replay + imitation",
        "network_parameters": sum(p.numel() for p in agent.online.parameters()),
        "gradient_updates": agent.updates,
        "configuration": {
            "workers": args.workers,
            "jobs": args.jobs,
            "episodes": args.episodes,
            "demo_episodes": args.demo_episodes,
            "training_seed_start": args.seed,
            "evaluation_seeds": args.eval_seeds,
            "evaluation_jobs": args.eval_jobs,
            "trace_sha256": trace_hash,
            "legacy_model_included": legacy is not None,
        },
        "training_history": history,
        "evaluation_runs": rows,
        "summary": summary,
        "limitations": [
            "Simulated energy and carbon; Alibaba arrival timing only, rescaled",
            "Same fixed reward as v1; different training budgets",
            "One learned-agent training seed; no statistical superiority claim",
            "No physical deployment of RL policy",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Report:", args.output, "Model:", args.model)


if __name__ == "__main__":
    main()
