"""Evaluate independently trained v2 checkpoints on matched fresh scenarios."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from train_dqn_v2 import episode

from helios.rl.rewards import scheduling_score
from helios.rl.scenarios_v2 import ScenarioEnv, load_trace, scenario
from helios.rl.v2 import AdvancedAgent
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/rl_replications.json")
    )
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or len(args.models) < 2:
        parser.error("Supply at least two distinct independently trained checkpoints")
    torch.set_num_threads(1)
    hashes = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.models
    }
    if len(set(hashes.values())) != len(args.models):
        raise ValueError("Duplicate checkpoint contents")
    agents = []
    for path in args.models:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["schema_version"] != 2 or checkpoint["worker_count"] != 30:
            raise ValueError("Expected 30-worker v2 checkpoint")
        agent = AdvancedAgent(30, seed=42)
        agent.online.load_state_dict(checkpoint["model_state_dict"])
        agent.online.eval()
        agents.append(agent)
    arrivals, checksum = load_trace(Path("datasets/processed/alibaba.csv"))
    if len(arrivals) < 6000:
        raise ValueError("Need at least 6000 trace observations")
    env = ScenarioEnv(worker_count=30, job_count=200, simulate_failures=True)
    rows = []
    for index, seed in enumerate(range(9001, 9006)):
        start = 5000 + 200 * index
        cases = (
            ("normal", 20, None),
            ("congested", 5, None),
            ("alibaba_arrivals", 5, arrivals[start : start + 200]),
        )
        for name, gap, window in cases:
            workers, jobs = scenario(30, 200, seed, gap, window)
            base = run_simulation(
                workers, jobs, policy=Policy.BALANCED, seed=seed, simulate_failures=True
            )
            base_metrics = {
                **base.metrics(),
                "reward": scheduling_score(base.attempts, base.jobs),
            }
            for path, agent in zip(args.models, agents, strict=True):
                result = episode(env, agent, workers, jobs, seed)
                keys = (
                    "reward",
                    "emissions_grams",
                    "completion_rate",
                    "mean_response_seconds",
                )
                rows.append(
                    {
                        "model": str(path),
                        "scenario": name,
                        "seed": seed,
                        "trace_start_row": start if window is not None else None,
                        "agent": {k: result[k] for k in keys},
                        "balanced": {k: base_metrics[k] for k in keys},
                    }
                )
            print(name, seed, "evaluated", flush=True)
    summary = []
    for name in ("normal", "congested", "alibaba_arrivals"):
        per_model = []
        for path in args.models:
            group = [
                r for r in rows if r["scenario"] == name and r["model"] == str(path)
            ]
            deltas = {
                k: mean(r["agent"][k] - r["balanced"][k] for r in group)
                for k in group[0]["agent"]
                if all(
                    r["agent"][k] is not None and r["balanced"][k] is not None
                    for r in group
                )
            }
            per_model.append({"model": str(path), "mean_paired_deltas": deltas})
        rewards = [m["mean_paired_deltas"]["reward"] for m in per_model]
        summary.append(
            {
                "scenario": name,
                "per_model": per_model,
                "mean_reward_delta_across_models": mean(rewards),
                "sd_reward_delta_across_models": stdev(rewards),
            }
        )
    report = {
        "data_origin": "SIMULATION_WITH_FRESH_TRACE_WINDOWS",
        "trace_sha256": checksum,
        "evaluation_seeds": list(range(9001, 9006)),
        "models": [str(p) for p in args.models],
        "model_sha256": hashes,
        "summary": summary,
        "runs": rows,
        "limitations": [
            "Caller must supply independently trained models; no independence verification from checkpoint metadata",
            "Descriptive variability only; paired scenarios are shared across models",
            "All energy/carbon results are simulated",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
