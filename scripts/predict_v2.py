"""Predict a supported workload under a known hardware identity."""

import argparse
import json
from pathlib import Path

import joblib

from helios.prediction.v2 import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("experiments/models/predictor_v2.joblib")
    )
    parser.add_argument("--worker-id", default="LOCAL-001")
    parser.add_argument("--kind", required=True)
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--iterations", required=True, type=int)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    # Only load a locally generated, trusted joblib file.
    bundle = joblib.load(args.model)
    results = [
        predict(bundle, args.worker_id, args.kind, args.size, args.iterations, threads)
        for threads in args.threads
    ]
    print(json.dumps(sorted(results, key=lambda row: row["runtime_seconds"]), indent=2))


if __name__ == "__main__":
    main()
