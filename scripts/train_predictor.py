"""Train HELIOS runtime and energy prediction models."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib

from helios.prediction.features import load_benchmarks
from helios.prediction.training import train_prediction_bundle


def main():
    parser = argparse.ArgumentParser(description="Train HELIOS prediction models")

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("datasets/benchmarks/helios_bench.csv"),
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("experiments/models/predictor.joblib"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path("experiments/results/prediction.json"),
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    frame = load_benchmarks(args.data)

    bundle, report = train_prediction_bundle(
        frame,
        seed=args.seed,
    )

    report["dataset"] = {
        "path": str(args.data),
        "sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "observations": len(frame),
        "workers": int(frame["worker_id"].nunique()),
    }

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle, args.model)

    report["model_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()

    args.report.write_text(json.dumps(report, indent=2) + "\n")

    runtime = report["runtime"]

    print("=" * 75)
    print("HELIOS-PREDICT | MODEL EVALUATION")
    print("=" * 75)

    print("Observations:", len(frame))
    print("Training:", runtime["training_observations"])
    print("Held-out testing:", runtime["holdout_observations"])

    print("\nGROUPED CROSS-VALIDATION")

    for name, scores in runtime["cross_validation"].items():
        print(
            f"{name:<22}"
            f"MAE={scores['mae']:.6f}s  "
            f"RMSE={scores['rmse']:.6f}s  "
            f"MAPE={scores['mape_percent']:.2f}%"
        )

    print("\nSelected model:", runtime["selected_model"])

    print("\nHELD-OUT TEST RESULTS")

    for name, value in runtime["holdout_metrics"].items():
        print(f"{name}: {value:.6f}")

    print("\nMeasured energy observations:")
    print(report["measured_energy_observations"])

    print("Energy model status:")
    print(report["energy_status"])

    print("\nModel:", args.model)
    print("Report:", args.report)


if __name__ == "__main__":
    main()
