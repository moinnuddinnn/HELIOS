"""Tune Ridge using original fit groups; compare on a new measurement session."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from helios.prediction.v2 import (
    HARDWARE,
    INPUTS,
    Model,
    calibrate_interval,
    cv_folds,
    features,
    group_ids,
    load_dataset,
    make_model,
    metrics,
)

ALPHAS = (0.01, 0.1, 0.5, 2.0, 10.0, 50.0)


def fit_ridge(frame, alpha):
    model = Model("complexity_ridge", 42)
    x = features(frame)
    model.scaler = StandardScaler().fit(x)
    model.estimator = Ridge(alpha=alpha).fit(
        model.scaler.transform(x), np.log(frame.runtime_seconds.to_numpy(float))
    )
    return model


def subset(frame, groups):
    return frame.loc[group_ids(frame).isin(groups)]


def check_partitions(frame, partitions):
    sets = [set(partitions[key]) for key in ("fit", "calibration", "test")]
    if sum(map(len, sets)) != len(set.union(*sets)):
        raise ValueError("Overlapping benchmark partitions")
    if set.union(*sets) != set(group_ids(frame)):
        raise ValueError("Partitions do not cover the original catalog")


def tune(frame, partitions):
    check_partitions(frame, partitions)
    fit = subset(frame, partitions["fit"])
    cal = subset(frame, partitions["calibration"])
    scores = []
    with threadpool_limits(limits=1):
        for alpha in ALPHAS:
            errors = []
            for train, val in cv_folds(fit, 42):
                model = fit_ridge(train, alpha)
                errors.append(
                    metrics(val.runtime_seconds, model.predict_log(val))[
                        "mean_absolute_log_error"
                    ]
                )
            scores.append({"alpha": alpha, "cv_log_mae": mean(errors)})
        best = min(scores, key=lambda row: row["cv_log_mae"])
        model = fit_ridge(fit, best["alpha"])
        radius = calibrate_interval(cal, model.predict_log(cal))
    return model, radius, scores, best


def assess(model, radius, frame):
    with threadpool_limits(limits=1):
        pred = model.predict_log(frame)
        single = frame.iloc[:1]
        start = perf_counter()
        for _ in range(100):
            model.predict_log(single)
        latency = (perf_counter() - start) / 100
    inside = np.abs(np.log(frame.runtime_seconds.to_numpy(float)) - pred) <= radius
    coverage = frame.assign(covered=inside).groupby(group_ids(frame)).covered.all()
    return {
        **metrics(frame.runtime_seconds, pred),
        "interval_factor": math.exp(radius),
        "row_coverage": float(inside.mean()),
        "group_coverage": float(coverage.mean()),
        "mean_single_row_model_seconds": latency,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument(
        "--original", type=Path, default=Path("datasets/benchmarks/helios_bench_v2.csv")
    )
    parser.add_argument(
        "--bundle", type=Path, default=Path("experiments/models/predictor_v2.joblib")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/predictor_validation.json"),
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path("experiments/models/predictor_candidate.joblib"),
    )
    args = parser.parse_args()
    if args.candidate.resolve() == args.bundle.resolve():
        parser.error("Candidate must not replace deployed bundle")
    original, original_sha = load_dataset(args.original)
    fresh, fresh_sha = load_dataset(args.fresh)
    if original_sha == fresh_sha:
        raise ValueError("Fresh measurements must be a separate dataset")
    if not original[HARDWARE].iloc[0].equals(fresh[HARDWARE].iloc[0]):
        raise ValueError("Hardware differs from original profile")
    if set(map(tuple, original[INPUTS].to_numpy())) != set(
        map(tuple, fresh[INPUTS].to_numpy())
    ):
        raise ValueError("Fresh measurements must cover the same configuration catalog")
    bundle = joblib.load(args.bundle)  # Only load your trusted local model.
    if bundle["selected_model"] != "complexity_ridge":
        raise ValueError("Expected original Complexity Ridge bundle")
    if bundle["profile"] != original[HARDWARE].iloc[0].to_dict():
        raise ValueError("Bundle hardware profile does not match original dataset")
    parts = bundle["partitions"]
    model, radius, scores, best = tune(original, parts)
    test = subset(fresh, parts["test"])
    old = assess(bundle["model"], bundle["interval_log_radius"], test)
    new = assess(model, radius, test)
    baseline = make_model("workload_thread_median", 42).fit(
        subset(original, parts["fit"])
    )
    with threadpool_limits(limits=1):
        base = metrics(test.runtime_seconds, baseline.predict_log(test))
    report = {
        "data_origin": "FRESH_LOCAL_BENCHMARK_REPEAT_SESSION",
        "original_sha256": original_sha,
        "frozen_bundle_sha256": hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        "fresh_sha256": fresh_sha,
        "fit_groups": parts["fit"],
        "calibration_groups": parts["calibration"],
        "test_groups": parts["test"],
        "fresh_test_observations": len(test),
        "cv_candidates": scores,
        "selected_alpha": best["alpha"],
        "frozen_v2": old,
        "ridge_candidate": new,
        "grouped_median": base,
        "limitations": [
            "New measurement session, same hardware and configuration catalog",
            "Candidate alpha selected using original fit groups only",
            "Original calibration groups used for interval; fresh test groups not used for tuning",
            "Single-row model timing excludes network and dispatch overhead",
            "No physical energy prediction; no automatic deployment",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.candidate.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {**bundle, "model": model, "interval_log_radius": radius}, args.candidate
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
