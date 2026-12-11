"""Summarize actual v2 benchmark results without inventing energy labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path):
    frame = pd.read_csv(path)
    if (
        frame.empty
        or not frame["runtime_seconds"].gt(0).all()
        or not np.isfinite(frame["runtime_seconds"]).all()
    ):
        raise ValueError("Missing or invalid runtime observations")
    key = ["worker_id", "config_id", "repetition"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate observations")
    groups = frame.groupby(["worker_id", "config_id"])["runtime_seconds"]
    dispersion = groups.std() / groups.mean()
    measured = frame["energy_method"].eq("INTEL_RAPL_PACKAGE")
    report = {
        "data_origin": "LOCAL_BENCHMARK_V2",
        "source_file": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "observations": len(frame),
        "workers": int(frame["worker_id"].nunique()),
        "unique_configurations": int(groups.ngroups),
        "thread_settings": sorted(map(int, frame["threads"].unique())),
        "energy_measured_rows": int(measured.sum()),
        "energy_unavailable_rows": int(frame["energy_method"].eq("UNAVAILABLE").sum()),
        "median_within_config_runtime_cv": (
            None if dispersion.dropna().empty else float(dispersion.median())
        ),
        "workloads": [],
    }
    for name, subset in frame.groupby("workload_type"):
        report["workloads"].append(
            {
                "workload_type": name,
                "observations": len(subset),
                "median_runtime_seconds": float(subset["runtime_seconds"].median()),
                "p95_runtime_seconds": float(subset["runtime_seconds"].quantile(0.95)),
                "median_batch_runtime_seconds": float(
                    subset["batch_runtime_seconds"].median()
                ),
                "median_sampled_peak_rss_mb": float(
                    subset["sampled_peak_rss_mb"].median()
                ),
            }
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("datasets/benchmarks/helios_bench_v2.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/benchmark_v2.json")
    )
    args = parser.parse_args()
    report = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
