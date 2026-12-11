"""Compare ML-predicted computational configurations."""

import argparse
from pathlib import Path

import joblib

from helios.benchmark.hardware import discover_hardware
from helios.prediction.inference import rank_configurations


def main():
    parser = argparse.ArgumentParser(description="HELIOS AI workload predictor")

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("experiments/models/predictor.joblib"),
    )

    parser.add_argument(
        "--worker-id",
        default="LOCAL-001",
    )

    parser.add_argument(
        "--kind",
        default="train_mlp",
    )

    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=10)

    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4],
    )

    parser.add_argument(
        "--mode",
        choices=["fastest", "energy", "carbon"],
        default="fastest",
    )

    parser.add_argument(
        "--assumed-power-watts",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--carbon-intensity",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    # Load only trusted, locally generated model artifacts.
    bundle = joblib.load(args.model)

    hardware = discover_hardware()

    requests = [
        {
            "worker_id": args.worker_id,
            "cpu_model": hardware.cpu_model,
            "logical_cores": hardware.logical_cores,
            "total_ram_mb": hardware.total_ram_mb,
            "workload_type": args.kind,
            "size": args.size,
            "iterations": args.iterations,
            "threads": threads,
        }
        for threads in args.threads
    ]

    results = rank_configurations(
        bundle,
        requests,
        mode=args.mode,
        assumed_power_watts=args.assumed_power_watts,
        carbon_intensity=args.carbon_intensity,
    )

    print("=" * 75)
    print("HELIOS-PREDICT | AI RESOURCE SELECTION")
    print("=" * 75)

    print("Workload:", args.kind)
    print("Size:", args.size)
    print("Iterations:", args.iterations)
    print("Optimization mode:", args.mode)

    for result in results:
        print("\nThreads:", result["threads"])

        print(
            "Predicted runtime:",
            f"{result['predicted_runtime_seconds']:.6f}s",
        )

        print(
            "Predicted energy (J):",
            result["predicted_energy_joules"],
        )

        print(
            "Estimated emissions (g):",
            result["predicted_emissions_grams"],
        )

        print("Energy method:", result["energy_method"])

    best = results[0]

    print("\n" + "=" * 75)
    print("RECOMMENDED CONFIGURATION")
    print("=" * 75)

    print("Worker:", best["worker_id"])
    print("Threads:", best["threads"])

    print(
        "Predicted runtime:",
        f"{best['predicted_runtime_seconds']:.6f}s",
    )


if __name__ == "__main__":
    main()
