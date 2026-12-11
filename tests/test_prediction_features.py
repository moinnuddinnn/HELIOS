import pandas as pd
import pytest

from helios.prediction.features import (
    FEATURES,
    configuration_groups,
    grouped_holdout,
    load_benchmarks,
    measured_energy_rows,
    validate_features,
)


@pytest.fixture
def sample_frame():
    rows = []

    for size in [16, 32, 64, 128]:
        for threads in [1, 4]:
            rows.append(
                {
                    "worker_id": "LOCAL-001",
                    "cpu_model": "Test CPU",
                    "workload_type": "train_mlp",
                    "logical_cores": 8,
                    "total_ram_mb": 8192,
                    "size": size,
                    "iterations": 5,
                    "threads": threads,
                    "runtime_seconds": size / threads / 100,
                    "energy_joules": 10.0,
                    "energy_method": "INTEL_RAPL_PACKAGE",
                    "energy_scope": "single_cpu_package",
                }
            )

    return pd.DataFrame(rows)


def test_feature_selection(sample_frame):
    result = validate_features(sample_frame)

    assert list(result.columns) == FEATURES
    assert "runtime_seconds" not in result
    assert "energy_joules" not in result


def test_missing_feature(sample_frame):
    with pytest.raises(ValueError):
        validate_features(sample_frame.drop(columns=["size"]))


def test_invalid_threads(sample_frame):
    sample_frame["threads"] = 100

    with pytest.raises(ValueError):
        validate_features(sample_frame)


def test_grouped_split(sample_frame):
    train, test = grouped_holdout(sample_frame)

    assert len(train) + len(test) == len(sample_frame)

    assert set(configuration_groups(train)).isdisjoint(configuration_groups(test))


def test_grouped_split_reproducibility(sample_frame):
    first, _ = grouped_holdout(sample_frame, seed=42)
    second, _ = grouped_holdout(sample_frame, seed=42)

    assert first.equals(second)


def test_estimates_excluded_from_energy_training(sample_frame):
    sample_frame.loc[0, "energy_method"] = "ESTIMATED_CONSTANT_POWER"

    result = measured_energy_rows(sample_frame)

    assert len(result) == len(sample_frame) - 1


def test_invalid_energy_excluded(sample_frame):
    sample_frame.loc[0, "energy_joules"] = float("nan")

    result = measured_energy_rows(sample_frame)

    assert len(result) == len(sample_frame) - 1


def test_load_dataset(sample_frame, tmp_path):
    path = tmp_path / "bench.csv"

    sample_frame.to_csv(path, index=False)

    assert len(load_benchmarks(path)) == len(sample_frame)
