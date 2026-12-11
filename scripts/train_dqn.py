"""Train and evaluate the HELIOS reinforcement-learning scheduler."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from helios.rl.dqn import DQNAgent
from helios.rl.environment import SchedulingEnv
from helios.rl.rewards import scheduling_score
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def train(agent, env, episodes, seed):
    """Train the scheduling agent."""

    history = []
    global_steps = 0

    for episode in range(episodes):
        state, info = env.reset(seed=seed + episode)

        exploration_progress = episode / max(1, int(episodes * 0.8))

        epsilon = max(
            0.05,
            1.0 - 0.95 * exploration_progress,
        )

        terminated = False
        truncated = False

        total_reward = 0.0
        losses = []

        while not (terminated or truncated):
            action = agent.select_action(
                state,
                info["action_mask"],
                epsilon,
            )

            next_state, reward, terminated, truncated, next_info = env.step(action)

            done = terminated or truncated

            agent.remember(
                state,
                action,
                reward,
                next_state,
                done,
                next_info["action_mask"],
            )

            global_steps += 1

            if global_steps % 4 == 0:
                loss = agent.learn()

                if loss is not None:
                    losses.append(loss)

            total_reward += reward

            state = next_state
            info = next_info

        metrics = env.result.metrics()

        row = {
            "episode": episode + 1,
            "seed": seed + episode,
            "epsilon": epsilon,
            "reward": total_reward,
            "mean_loss": mean(losses) if losses else None,
            **metrics,
        }

        history.append(row)

        print(
            f"Episode {episode + 1:03d}/{episodes:03d} "
            f"| Reward={total_reward:8.2f} "
            f"| Completed={metrics['completed']:3d} "
            f"| Carbon={metrics['emissions_grams']:8.3f}g "
            f"| Epsilon={epsilon:.3f}",
            flush=True,
        )

    return history


def evaluate_agent(agent, workers, jobs, seed):
    """Evaluate the learned policy without exploration."""

    env = SchedulingEnv(
        worker_count=workers,
        job_count=jobs,
        simulate_failures=True,
    )

    state, info = env.reset(seed=seed)

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = agent.select_action(
            state,
            info["action_mask"],
            epsilon=0.0,
        )

        state, _, terminated, truncated, info = env.step(action)

    result = env.result

    env.close()

    return result


def result_row(result, seed):
    """Compute the shared experimental objective."""

    return {
        "seed": seed,
        "reward": scheduling_score(
            result.attempts,
            result.jobs,
        ),
        **result.metrics(),
    }


def evaluate(agent, worker_count, job_count, seeds):
    """Compare DQN against all conventional policies."""

    results = {policy.value: [] for policy in Policy}

    results["dqn"] = []

    for seed in seeds:
        workers = generate_workers(
            count=worker_count,
            seed=seed,
        )

        workloads = generate_workloads(
            count=job_count,
            seed=seed,
        )

        print(f"\nEvaluating held-out seed {seed}")

        for policy in Policy:
            result = run_simulation(
                workers,
                workloads,
                policy=policy,
                seed=seed,
                simulate_failures=True,
            )

            results[policy.value].append(result_row(result, seed))

        learned = evaluate_agent(
            agent,
            worker_count,
            job_count,
            seed,
        )

        results["dqn"].append(result_row(learned, seed))

    summary = []

    for name, runs in results.items():
        completed = sum(item["completed"] for item in runs)

        energy = sum(item["energy_kwh"] for item in runs)

        row = {
            "policy": name,
            "mean_reward": mean(item["reward"] for item in runs),
            "mean_energy_kwh": mean(item["energy_kwh"] for item in runs),
            "mean_emissions_grams": mean(item["emissions_grams"] for item in runs),
            "mean_response_seconds": mean(
                item["mean_response_seconds"] for item in runs
            ),
            "mean_completion_rate": mean(item["completion_rate"] for item in runs),
            "mean_deadline_success_rate": mean(
                item["deadline_success_rate"] for item in runs
            ),
            "energy_per_completed_job_wh": (
                energy * 1000 / completed if completed else None
            ),
        }

        summary.append(row)

    return results, summary


def main():
    parser = argparse.ArgumentParser(description="HELIOS Deep Q-learning experiments")

    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--eval-jobs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--eval-seeds",
        type=int,
        nargs="+",
        default=[142, 143, 144],
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("experiments/models/dqn.pt"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/dqn_evaluation.json"),
    )

    args = parser.parse_args()

    if (
        min(
            args.workers,
            args.jobs,
            args.episodes,
            args.eval_jobs,
        )
        < 1
    ):
        parser.error("Experiment sizes must be positive")

    training_seeds = set(range(args.seed, args.seed + args.episodes))

    if training_seeds.intersection(args.eval_seeds):
        parser.error("Training and evaluation seeds overlap")

    # Limit CPU usage for lightweight laptop training.
    torch.set_num_threads(1)

    env = SchedulingEnv(
        worker_count=args.workers,
        job_count=args.jobs,
        simulate_failures=True,
    )

    agent = DQNAgent(
        observation_size=env.observation_space.shape[0],
        action_count=env.action_space.n,
        seed=args.seed,
    )

    parameters = sum(parameter.numel() for parameter in agent.online.parameters())

    print("=" * 90)
    print("HELIOS-RL | DEEP REINFORCEMENT LEARNING")
    print("=" * 90)

    print("Workers:", args.workers)
    print("Episodes:", args.episodes)
    print("Jobs per episode:", args.jobs)
    print("Network parameters:", parameters)
    print("Training device: CPU")
    print("Data origin: SYNTHETIC_SIMULATION")

    history = train(
        agent,
        env,
        args.episodes,
        args.seed,
    )

    env.close()

    results, summary = evaluate(
        agent,
        args.workers,
        args.eval_jobs,
        args.eval_seeds,
    )

    print("\n" + "=" * 100)
    print("HELIOS | REINFORCEMENT-LEARNING COMPARISON")
    print("=" * 100)

    print(
        f"{'Policy':<15}"
        f"{'Reward':>12}"
        f"{'Energy(kWh)':>15}"
        f"{'Carbon(g)':>14}"
        f"{'Response(s)':>15}"
        f"{'Done(%)':>12}"
    )

    print("-" * 100)

    for row in summary:
        print(
            f"{row['policy']:<15}"
            f"{row['mean_reward']:>12.2f}"
            f"{row['mean_energy_kwh']:>15.5f}"
            f"{row['mean_emissions_grams']:>14.4f}"
            f"{row['mean_response_seconds']:>15.2f}"
            f"{row['mean_completion_rate'] * 100:>12.2f}"
        )

    args.model.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "schema_version": 1,
            "worker_count": int(args.workers),
            "observation_size": int(agent.observation_size),
            "action_count": int(agent.action_count),
            "model_state_dict": agent.online.state_dict(),
        },
        args.model,
    )

    report = {
        "data_origin": "SYNTHETIC_SIMULATION",
        "algorithm": "DQN",
        "network_parameters": parameters,
        "gradient_updates": agent.updates,
        "configuration": {
            "workers": args.workers,
            "episodes": args.episodes,
            "jobs_per_episode": args.jobs,
            "training_seeds": sorted(training_seeds),
            "evaluation_seeds": args.eval_seeds,
            "evaluation_jobs": args.eval_jobs,
            "simulate_failures": True,
        },
        "training_history": history,
        "evaluation_runs": results,
        "summary": summary,
    }

    args.output.write_text(json.dumps(report, indent=2) + "\n")

    print("\nModel saved:", args.model)
    print("Experimental results:", args.output)


if __name__ == "__main__":
    main()
