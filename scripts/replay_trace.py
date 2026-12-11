"""Compare schedulers with trace-derived arrivals and a historical CEA factor."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

from helios.data.importers import sha256_file
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mean-gap", type=float, default=20)
    parser.add_argument("--start-row", type=int, default=0)
    args = parser.parse_args()
    if args.jobs < 2 or args.mean_gap <= 0 or args.start_row < 0:
        parser.error("Need at least two jobs, positive mean gap and nonnegative offset")
    trace = Path("datasets/processed/alibaba.csv")
    manifest = json.loads(trace.with_suffix(".manifest.json").read_text())
    if sha256_file(trace) != manifest["output_sha256"]:
        raise SystemExit("Processed trace does not match manifest")
    with trace.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))[args.start_row : args.start_row + args.jobs]
    if len(rows) != args.jobs:
        parser.error("Not enough imported jobs for this window")
    arrival = [float(row["arrival_seconds"]) for row in rows]
    span = arrival[-1] - arrival[0]
    if span <= 0:
        parser.error(
            "Selected window has no positive arrival span; choose another offset"
        )
    scale = args.mean_gap * (args.jobs - 1) / span
    jobs = generate_workloads(count=args.jobs, seed=args.seed)
    jobs = [
        job.model_copy(
            update={
                "arrival_seconds": (time - arrival[0]) * scale,
                "deadline_seconds": (time - arrival[0]) * scale
                + job.time_budget_seconds,
            }
        )
        for job, time in zip(jobs, arrival, strict=True)
    ]
    cea = Path("datasets/reference/cea_v22.csv")
    with cea.open(newline="", encoding="utf-8") as source:
        factor = next(
            float(row["carbon_intensity_gco2_kwh"])
            for row in csv.DictReader(source)
            if row["financial_year"] == "2025-26"
        )
    workers = generate_workers(count=30, seed=args.seed)
    results = []
    # Scoped override of the existing estimator, only inside this offline experiment.
    with patch("helios.simulator.estimator.carbon_intensity", return_value=factor):
        for policy in Policy:
            row = run_simulation(
                workers, jobs, policy=policy, seed=args.seed, simulate_failures=True
            ).metrics()
            row["data_origin"] = "TRACE_INFORMED_SIMULATION"
            results.append(row)
            print(
                policy.value,
                "completed",
                row["completed"],
                "energy kWh",
                round(row["energy_kwh"], 5),
            )
    report = {
        "data_origin": "TRACE_INFORMED_SIMULATION",
        "arrival_source": manifest,
        "start_row": args.start_row,
        "jobs": args.jobs,
        "seed": args.seed,
        "arrival_time_scale": scale,
        "target_mean_gap_seconds": args.mean_gap,
        "carbon_factor_gco2_kwh": factor,
        "carbon_source": "CEA v22 FY2025-26 annual national factor",
        "cea_reference_sha256": sha256_file(cea),
        "limitations": [
            "Only arrival patterns are trace-derived; scaled to target mean gap",
            "Hardware, job demand, deadlines, power and failure model remain synthetic",
            "Annual national factor is identical across regions and times",
            "Alibaba observed job elapsed time is not used as device runtime",
        ],
        "results": results,
    }
    path = Path("experiments/results/trace_replay.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("Report:", path)


if __name__ == "__main__":
    main()
