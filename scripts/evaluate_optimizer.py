"""Compare grid-based online dispatch, rolling MILP and offline oracle."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from helios.optimization.model import BALANCED, greedy, metrics, nondominated, solve
from helios.optimization.scheduling import catalog, rolling
from helios.rl.scenarios_v2 import load_trace, scenario

WEIGHT_SWEEP = {
    "balanced": BALANCED,
    "energy": (1, 0, 0, 0),
    "carbon": (0, 1, 0, 0),
    "response": (0, 0, 1, 0),
    "reliability": (0, 0, 0, 1),
    "carbon_response": (0, 0.5, 0.5, 0),
}


def plan_row(plan, submitted):
    return {
        **metrics(plan.selected, submitted),
        "solver_status": plan.status,
        "objective": plan.objective,
        "dual_bound": plan.dual_bound,
        "mip_gap": plan.mip_gap,
    }


def evaluate(workers, jobs, args, pareto=False):
    t0 = perf_counter()
    options = catalog(workers, jobs, args.slot_seconds)
    catalog_seconds = perf_counter() - t0
    rows = []
    for name, optimize in (("online_greedy_edf", False), ("online_rolling_milp", True)):
        t0 = perf_counter()
        selected, statuses = rolling(
            workers,
            jobs,
            slot_seconds=args.slot_seconds,
            horizon_slots=args.horizon_slots,
            pending_limit=args.pending_limit,
            time_limit=args.online_limit,
            optimize=optimize,
        )
        rows.append(
            {
                "policy": name,
                **metrics(selected, len(jobs)),
                "planning_wall_seconds": perf_counter() - t0,
                "solver_status_counts": statuses,
            }
        )
    t0 = perf_counter()
    baseline = greedy(
        options,
        order=[
            job.workload_id
            for job in sorted(
                jobs, key=lambda job: (job.arrival_seconds, job.workload_id)
            )
        ],
    )
    rows.append(
        {
            "policy": "offline_greedy",
            **plan_row(baseline, len(jobs)),
            "planning_wall_seconds": perf_counter() - t0,
        }
    )
    t0 = perf_counter()
    oracle = solve(options, time_limit=args.offline_limit)
    rows.append(
        {
            "policy": "offline_milp",
            **plan_row(oracle, len(jobs)),
            "planning_wall_seconds": perf_counter() - t0,
        }
    )
    sweep = []
    if pareto:
        for label, weights in WEIGHT_SWEEP.items():
            plan = (
                oracle
                if label == "balanced"
                else solve(options, weights, args.offline_limit)
            )
            sweep.append(
                {
                    "weights_name": label,
                    "weights": list(weights),
                    **plan_row(plan, len(jobs)),
                }
            )
    return (
        rows,
        sweep,
        {"catalog_options": len(options), "catalog_seconds": catalog_seconds},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[6101, 6102, 6103])
    parser.add_argument("--slot-seconds", type=int, default=15)
    parser.add_argument("--horizon-slots", type=int, default=4)
    parser.add_argument("--pending-limit", type=int, default=12)
    parser.add_argument("--online-limit", type=float, default=0.25)
    parser.add_argument("--offline-limit", type=float, default=3)
    parser.add_argument(
        "--trace", type=Path, default=Path("datasets/processed/alibaba.csv")
    )
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--no-pareto", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/optimization_v2.json")
    )
    args = parser.parse_args()
    if min(args.workers, args.jobs, args.slot_seconds, args.pending_limit) < 1:
        parser.error("Invalid experiment sizes")
    if args.horizon_slots < 0 or min(args.online_limit, args.offline_limit) <= 0:
        parser.error("Invalid solver limits")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    trace, trace_hash = (None, None) if args.no_trace else load_trace(args.trace)
    if trace is not None and (
        args.jobs < 2 or len(trace) < 2000 + len(args.seeds) * args.jobs
    ):
        parser.error("Trace too short for held-out optimization windows")
    rows = []
    pareto_runs = []
    scenarios = [("normal", 20), ("congested", 5)]
    if trace is not None:
        scenarios.append(("alibaba_arrivals", 5))
    for name, gap in scenarios:
        for index, seed in enumerate(args.seeds):
            start = 2000 + index * args.jobs
            window = (
                trace[start : start + args.jobs] if name == "alibaba_arrivals" else None
            )
            workers, jobs = scenario(args.workers, args.jobs, seed, gap, window)
            run, sweep, metadata = evaluate(
                workers, jobs, args, pareto=not args.no_pareto and index == 0
            )
            for row in run:
                record = {"scenario": name, "seed": seed, **metadata, **row}
                rows.append(record)
                print(
                    name,
                    seed,
                    row["policy"],
                    "completed",
                    row["completed"],
                    "carbon",
                    round(row["emissions_grams"], 3),
                    row.get("solver_status", row.get("solver_status_counts")),
                    flush=True,
                )
            if sweep:
                pareto_runs.append(
                    {
                        "scenario": name,
                        "seed": seed,
                        "solutions": sweep,
                        "sampled_nondominated": nondominated(sweep),
                    }
                )
    summary = []
    keys = (
        "completion_rate",
        "energy_kwh",
        "emissions_grams",
        "mean_response_seconds",
        "planning_wall_seconds",
    )
    for name, _ in scenarios:
        for policy in sorted({row["policy"] for row in rows}):
            group = [r for r in rows if r["scenario"] == name and r["policy"] == policy]
            averages = {}
            for key in keys:
                values = [r[key] for r in group if r[key] is not None]
                averages[f"mean_{key}"] = mean(values) if values else None
            summary.append(
                {"scenario": name, "policy": policy, "runs": len(group), **averages}
            )
    report = {
        "data_origin": "GRID_SIMULATION_WITH_OPTIONAL_TRACE_ARRIVALS",
        "configuration": {
            "workers": args.workers,
            "jobs": args.jobs,
            "seeds": args.seeds,
            "slot_seconds": args.slot_seconds,
            "horizon_slots": args.horizon_slots,
            "pending_limit": args.pending_limit,
            "online_limit": args.online_limit,
            "offline_limit": args.offline_limit,
            "trace_sha256": trace_hash,
            "trace_start_row": 2000 if trace is not None else None,
            "weights_energy_carbon_response_risk": list(BALANCED),
            "simulate_failures": False,
        },
        "limitations": [
            "Offline policies see future arrivals; online policies do not",
            "Discrete start grid; conservative worker reservations",
            "No failures or retries; compare only within this experiment",
            "Solver time limits may return feasible incumbents, not proven optima",
            "Power, carbon and computational work are synthetic",
            "Weighted sweep samples trade-offs; it is not a complete Pareto frontier",
        ],
        "runs": rows,
        "summary": summary,
        "pareto_runs": pareto_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Report:", args.output)


if __name__ == "__main__":
    main()
