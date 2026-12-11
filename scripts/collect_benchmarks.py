"""Generate the HELIOS-BENCH computational dataset."""

import argparse
import csv
import random
from pathlib import Path

from helios.benchmark.runner import run_benchmark


CONFIGURATIONS = [
    ("matrix_multiply", 256, 10),
    ("matrix_multiply", 256, 30),
    ("matrix_multiply", 512, 10),
    ("matrix_multiply", 512, 30),
    ("train_mlp", 16, 5),
    ("train_mlp", 16, 15),
    ("train_mlp", 64, 5),
    ("train_mlp", 64, 15),
    ("train_random_forest", 10, 1),
    ("train_random_forest", 30, 1),
    ("train_random_forest", 60, 1),
    ("train_random_forest", 100, 1),
]


def main():
    parser = argparse.ArgumentParser(description="Collect HELIOS hardware benchmarks")

    parser.add_argument(
        "--worker-id",
        default="LOCAL-001",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--assumed-power-watts",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/benchmarks/helios_bench.csv"),
    )

    args = parser.parse_args()

    if args.repeats < 1 or any(t < 1 for t in args.threads):
        parser.error("Repeats and threads must be positive")

    configurations = [
        (kind, size, iterations, threads, repeat)
        for kind, size, iterations in CONFIGURATIONS
        for threads in args.threads
        for repeat in range(args.repeats)
    ]

    random.Random(args.seed).shuffle(configurations)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("HELIOS-BENCH | HARDWARE DATA COLLECTION")
    print("=" * 75)

    print("Worker:", args.worker_id)
    print("Total executions:", len(configurations))

    measured = 0
    estimated = 0
    unavailable = 0

    with args.output.open("w", newline="") as file:
        writer = None

        for index, configuration in enumerate(configurations, start=1):
            kind, size, iterations, threads, repeat = configuration

            observation = run_benchmark(
                kind=kind,
                size=size,
                iterations=iterations,
                threads=threads,
                seed=args.seed + repeat,
                worker_id=args.worker_id,
                assumed_power_watts=args.assumed_power_watts,
            )

            observation["benchmark_id"] = f"{args.worker_id}-BENCH-{index:04d}"

            observation["repeat"] = repeat

            if writer is None:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(observation),
                )

                writer.writeheader()

            writer.writerow(observation)
            file.flush()

            method = observation["energy_method"]

            if method == "INTEL_RAPL_PACKAGE":
                measured += 1
            elif method == "ESTIMATED_CONSTANT_POWER":
                estimated += 1
            else:
                unavailable += 1

            print(
                f"[{index:03d}/{len(configurations):03d}] "
                f"{kind:<22} "
                f"size={size:<4} "
                f"threads={threads} "
                f"time={observation['runtime_seconds']:.4f}s "
                f"| {method}"
            )

    print("\n" + "=" * 75)
    print("BENCHMARK COLLECTION COMPLETE")
    print("=" * 75)

    print("Hardware energy readings:", measured)
    print("Estimated energy readings:", estimated)
    print("Unavailable energy readings:", unavailable)
    print("Dataset:", args.output)


if __name__ == "__main__":
    main()
