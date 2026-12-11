"""Collect resumable physical benchmark observations in a separate CSV."""

import argparse
import csv
import hashlib
import json
import platform
import random
import sys
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from helios.benchmark.hardware import discover_hardware
from helios.benchmark.v2 import calibrate, configurations, measure, prepare


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def load_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    keys = set()
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Incomplete CSV row; inspect before resuming")
        key = (row["config_id"], int(row["repetition"]))
        if key in keys:
            raise ValueError("Duplicate observation; inspect before resuming")
        keys.add(key)
    return rows


def collect(args):
    hardware = discover_hardware().to_dict()
    threads = tuple(sorted(set(args.threads)))
    if not threads or min(threads) < 1 or max(threads) > hardware["logical_cores"]:
        raise ValueError("Thread setting exceeds available logical CPU count")
    if args.repetitions < 1 or args.target_seconds <= 0 or args.limit < 0:
        raise ValueError("Invalid collection settings")
    configs = configurations(threads)
    if args.limit:
        # Select evenly across all six workload types, not just the first type.
        by_kind = {}
        for config in configs:
            by_kind.setdefault(config.workload_type, []).append(config)
        configs = [
            group[index]
            for index in range(max(map(len, by_kind.values())))
            for group in by_kind.values()
            if index < len(group)
        ][: args.limit]
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = out.with_suffix(".manifest.json")
    metadata = {
        "schema_version": 2,
        "worker_id": args.worker_id,
        "cpu_model": hardware["cpu_model"],
        "logical_cores": hardware["logical_cores"],
        "physical_cores": hardware["physical_cores"],
        "total_ram_mb": hardware["total_ram_mb"],
        "seed": args.seed,
        "threads": list(threads),
        "repetitions": args.repetitions,
        "target_seconds": args.target_seconds,
        "limit": args.limit,
        "config_ids": [config.config_id for config in configs],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in ("numpy", "scikit-learn", "psutil", "threadpoolctl")
        },
    }
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["settings"] != metadata:
            raise ValueError("Resume settings differ; choose a new output file")
        if old.get("complete") and (
            not out.exists() or sha256(out) != old.get("csv_sha256")
        ):
            raise ValueError("Completed CSV checksum mismatch")
    elif out.exists():
        raise ValueError("CSV exists without manifest; choose a new output file")
    else:
        atomic_json(manifest, {"settings": metadata, "complete": False})
    existing = load_rows(out)
    done = {(r["config_id"], int(r["repetition"])) for r in existing}
    batches = {r["config_id"]: int(r["batch_count"]) for r in existing}
    expected = len(configs) * args.repetitions
    planned = [
        (config, rep) for rep in range(1, args.repetitions + 1) for config in configs
    ]
    if not done <= {(c.config_id, rep) for c, rep in planned}:
        raise ValueError("CSV contains unexpected observations")
    random.Random(args.seed).shuffle(planned)
    count = len(done)
    fields = list(existing[0]) if existing else None
    print(f"Starting from {count}/{expected} observations", flush=True)
    with out.open("a", newline="") as handle:
        for config, rep in planned:
            if (config.config_id, rep) in done:
                continue
            execute = prepare(config, seed=args.seed)
            if config.config_id not in batches:
                with threadpool_limits(limits=config.threads):
                    batches[config.config_id] = calibrate(execute, args.target_seconds)
            row = {
                "worker_id": args.worker_id,
                "repetition": rep,
                "seed": args.seed,
                **hardware,
                **measure(execute, config, batches[config.config_id]),
            }
            if fields is None:
                fields = list(row)
                csv.DictWriter(handle, fieldnames=fields).writeheader()
            csv.DictWriter(handle, fieldnames=fields).writerow(row)
            handle.flush()
            count += 1
            print(
                f"[{count}/{expected}] {config.config_id} rep={rep} "
                f"runtime={row['runtime_seconds']:.6f}s",
                flush=True,
            )
    atomic_json(
        manifest,
        {
            "settings": metadata,
            "complete": count == expected,
            "observations": count,
            "csv_sha256": sha256(out),
        },
    )
    print(f"COMPLETE: {count} observations in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", default="LOCAL-001")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--target-seconds", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit", type=int, default=0, help="Small pilot configuration count"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("datasets/benchmarks/helios_bench_v2.csv")
    )
    args = parser.parse_args()
    try:
        collect(args)
    except KeyboardInterrupt:
        print(
            "\nStopped. Re-run the same command to resume completed rows.",
            file=sys.stderr,
        )
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
