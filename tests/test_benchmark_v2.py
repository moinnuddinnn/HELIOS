"""Tests for the extended benchmark design."""

import math

import pytest

from helios.benchmark.v2 import calibrate, complexity, configurations, measure, prepare


def test_grid():
    configs = configurations()
    assert len(configs) == 144
    assert len({c.config_id for c in configs}) == 144
    assert len({c.workload_type for c in configs}) == 6
    assert len(configs) * 8 == 1152


@pytest.mark.parametrize(
    "kind",
    [
        "matrix_multiply",
        "train_mlp",
        "train_random_forest",
        "train_svm",
        "fft",
        "convolution",
    ],
)
def test_real_workload(kind):
    config = next(c for c in configurations((1,)) if c.workload_type == kind)
    result = prepare(config)()
    value = result["accuracy"] if result["accuracy"] is not None else result["checksum"]
    assert math.isfinite(value)
    assert complexity(config) > 0


def test_calibration_bounded():
    assert 1 <= calibrate(lambda: None, 0.01, 4) <= 4


def test_measurement():
    config = configurations((1,))[0]
    row = measure(lambda: {"checksum": 1.0, "accuracy": None}, config, 2)
    assert row["runtime_seconds"] > 0
    assert row["batch_runtime_seconds"] == row["runtime_seconds"] * 2
    assert row["sampled_peak_rss_mb"] >= row["rss_before_mb"]
    assert row["rss_sample_count"] >= 2
    assert row["energy_method"] in {"UNAVAILABLE", "INTEL_RAPL_PACKAGE"}
    if row["energy_method"] == "UNAVAILABLE":
        assert row["energy_joules"] is None


def test_bad_batch():
    with pytest.raises(ValueError):
        measure(lambda: None, configurations((1,))[0], 0)
