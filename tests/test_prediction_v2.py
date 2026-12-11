"""Regression tests for v2 grouped prediction and uncertainty."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from helios.prediction.v2 import (
    KINDS,
    calibrate_interval,
    cv_folds,
    evaluate,
    features,
    group_ids,
    load_dataset,
    metrics,
    predict,
    split_groups,
    validate,
)


@pytest.fixture(scope="module")
def frame():
    rows = []
    for index, kind in enumerate(KINDS):
        for size in range(1, 9):
            for threads in (1, 2, 4):
                for repetition in (1, 2):
                    rows.append(
                        {
                            "worker_id": "LOCAL-001",
                            "cpu_model": "test",
                            "logical_cores": 8,
                            "total_ram_mb": 8192.0,
                            "workload_type": kind,
                            "size": size,
                            "iterations": 1,
                            "threads": threads,
                            "complexity_proxy": float(size**2),
                            "repetition": repetition,
                            "runtime_seconds": 0.001
                            * (index + 1)
                            * size
                            / threads**0.3
                            * (1 + 0.01 * repetition),
                            "data_origin": "LOCAL_BENCHMARK_V2",
                            "runtime_origin": "MEASURED_BATCH_WALL_CLOCK_PER_INVOCATION",
                        }
                    )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained(frame):
    return evaluate(frame, optional=False)


def test_manifest(frame, tmp_path):
    path = tmp_path / "bench.csv"
    frame.to_csv(path, index=False)
    manifest = path.with_suffix(".manifest.json")
    manifest.write_text(
        json.dumps(
            {
                "complete": True,
                "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "observations": len(frame),
            }
        )
    )
    result, _ = load_dataset(path)
    assert len(result) == len(frame)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(path)


def test_duplicate_rejected(frame):
    with pytest.raises(ValueError, match="Duplicate"):
        validate(pd.concat([frame, frame.iloc[:1]]))


def test_invalid_runtime(frame):
    invalid = frame.copy()
    invalid.loc[0, "runtime_seconds"] = 0
    with pytest.raises(ValueError, match="Nonpositive"):
        validate(invalid)


def test_group_split(frame):
    parts = split_groups(frame)
    assert [len(v) for v in parts.values()] == [24, 12, 12]
    assert len(set().union(*map(set, parts.values()))) == 48
    assert parts == split_groups(frame)


def test_cv_no_leakage(frame):
    fit = frame.loc[group_ids(frame).isin(split_groups(frame)["fit"])]
    folds = list(cv_folds(fit))
    assert len(folds) == 4
    for train, val in folds:
        assert not set(group_ids(train)) & set(group_ids(val))
        assert len(set(group_ids(val))) == 6


def test_features_exclude_outcomes(frame):
    changed = frame.assign(runtime_seconds=999, cpu_seconds=42, accuracy=0.5)
    np.testing.assert_array_equal(features(frame), features(changed))


def test_metrics():
    result = metrics([1.0, 2.0], np.log([1.0, 2.0]))
    assert result["mae_seconds"] == pytest.approx(0)
    assert result["geometric_mean_error_factor"] == pytest.approx(1)


def test_interval(frame):
    cal = frame.loc[group_ids(frame).isin(split_groups(frame)["calibration"])]
    pred = np.log(cal.runtime_seconds.to_numpy()) + 0.5
    assert calibrate_interval(cal, pred) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Too few"):
        calibrate_interval(cal.iloc[:2], pred[:2])


def test_model_selection(trained):
    _, report = trained
    assert report["selected_model"] == min(
        report["cross_validation"],
        key=lambda name: report["cross_validation"][name]["mean_absolute_log_error"],
    )
    assert 0 <= report["interval"]["holdout_group_coverage"] <= 1
    assert report["energy_status"] == "NOT_TRAINED_IN_V2"


def test_prediction_roundtrip(trained, tmp_path):
    bundle, _ = trained
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    result = predict(loaded, "LOCAL-001", KINDS[0], 1, 1, 2)
    assert (
        0
        < result["lower_seconds"]
        <= result["runtime_seconds"]
        <= result["upper_seconds"]
    )
    assert result["energy_joules"] is None
    with pytest.raises(ValueError, match="Unsupported worker"):
        predict(loaded, "UNKNOWN", KINDS[0], 1, 1, 2)
    with pytest.raises(ValueError, match="outside"):
        predict(loaded, "LOCAL-001", KINDS[0], 100, 1, 2)
