"""Train and evaluate v2 predictors without modifying v1 artifacts."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import joblib

from helios.prediction.v2 import evaluate, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("datasets/benchmarks/helios_bench_v2.csv")
    )
    parser.add_argument(
        "--model", type=Path, default=Path("experiments/models/predictor_v2.joblib")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("experiments/results/prediction_v2.json")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()
    frame, sha = load_dataset(args.dataset)
    bundle, report = evaluate(frame, seed=args.seed, optional=not args.core_only)
    packages = ["numpy", "pandas", "scikit-learn", "joblib"]
    if "torch_mlp" in report["cross_validation"]:
        packages.append("torch")
    if "xgboost" in report["cross_validation"]:
        packages.append("xgboost")
    report["package_versions"] = {name: version(name) for name in packages}
    report["dataset_sha256"] = sha
    bundle["dataset_sha256"] = sha
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("SELECTED:", report["selected_model"])
    print("HOLDOUT:", json.dumps(report["holdout_metrics"], indent=2))
    print("INTERVAL:", json.dumps(report["interval"], indent=2))
    print("REPORT:", args.report)
    print("MODEL:", args.model)


if __name__ == "__main__":
    main()
