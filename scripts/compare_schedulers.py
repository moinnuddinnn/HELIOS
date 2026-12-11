"""Compare computational scheduling policies across random seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean

from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def main():
    parser = argparse.ArgumentParser(description="HELIOS scheduling experiments")

    parser.add_argument(
        "--workers",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
    )

    parser.add_argument(
        "--failures",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    results = {policy.value: [] for policy in Policy}

    for seed in args.seeds:
        workers = generate_workers(
            count=args.workers,
            seed=seed,
        )

        workloads = generate_workloads(
            count=args.jobs,
            seed=seed,
        )

        print(f"\nEvaluating simulation seed {seed}...")

        for policy in Policy:
            result = run_simulation(
                workers,
                workloads,
                policy=policy,
                seed=seed,
                simulate_failures=args.failures,
            )

            results[policy.value].append(
                {
                    "seed": seed,
                    **result.metrics(),
                }
            )

            print(f"  {policy.value}: completed evaluation")

    summary = []

    for policy, runs in results.items():
        completed = sum(run["completed"] for run in runs)

        total_energy = sum(run["energy_kwh"] for run in runs)

        row = {
            "policy": policy,
            "mean_completed": mean(run["completed"] for run in runs),
            "mean_energy_kwh": mean(run["energy_kwh"] for run in runs),
            "mean_emissions_grams": mean(run["emissions_grams"] for run in runs),
            "mean_response_seconds": mean(run["mean_response_seconds"] for run in runs),
            "mean_completion_rate": mean(run["completion_rate"] for run in runs),
            "mean_deadline_success_rate": mean(
                run["deadline_success_rate"] for run in runs
            ),
            "mean_failed_attempts": mean(run["failed_attempts"] for run in runs),
            "energy_per_completed_job_wh": (
                total_energy * 1000 / completed if completed else None
            ),
        }

        summary.append(row)

    print("\n" + "=" * 100)
    print("HELIOS | SCHEDULING BENCHMARK")
    print("=" * 100)

    print(f"Workers: {args.workers}")
    print(f"Jobs per experiment: {args.jobs}")
    print(f"Random seeds: {args.seeds}")
    print(f"Simulated failures: {args.failures}")
    print("Data origin: SYNTHETIC_SIMULATION")

    print("-" * 100)

    print(
        f"{'Policy':<16}"
        f"{'Energy(kWh)':>14}"
        f"{'Carbon(g)':>13}"
        f"{'Response(s)':>14}"
        f"{'Done(%)':>11}"
        f"{'Wh/job':>13}"
    )

    print("-" * 100)

    for row in summary:
        per_job = row["energy_per_completed_job_wh"]

        per_job_text = f"{per_job:.4f}" if per_job is not None else "N/A"

        print(
            f"{row['policy']:<16}"
            f"{row['mean_energy_kwh']:>14.4f}"
            f"{row['mean_emissions_grams']:>13.4f}"
            f"{row['mean_response_seconds']:>14.2f}"
            f"{row['mean_completion_rate'] * 100:>11.2f}"
            f"{per_job_text:>13}"
        )

    print("=" * 100)

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "data_origin": "SYNTHETIC_SIMULATION",
            "configuration": {
                "workers": args.workers,
                "jobs": args.jobs,
                "seeds": args.seeds,
                "failures": args.failures,
            },
            "summary": summary,
            "individual_runs": results,
        }

        args.output.write_text(json.dumps(report, indent=2) + "\n")

        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
