"""Check that hyperparameter tuning never reads the test labels."""

import numpy as np
import pandas as pd
import pytest

from helios.prediction.v2 import KINDS, group_ids, split_groups
from scripts.refine_predictor import assess, check_partitions, tune


@pytest.fixture
def data():
    return pd.DataFrame(
        [
            {
                "workload_type": kind,
                "size": size,
                "iterations": 1,
                "threads": threads,
                "complexity_proxy": size**2,
                "runtime_seconds": (index + 1) * size / threads**0.3 / 1000,
            }
            for index, kind in enumerate(KINDS)
            for size in range(1, 9)
            for threads in (1, 2, 4)
        ]
    )


def test_holdout_labels_do_not_affect_candidate(data):
    parts = split_groups(data)
    _, radius, scores, best = tune(data, parts)
    changed = data.copy()
    changed.loc[group_ids(changed).isin(parts["test"]), "runtime_seconds"] *= 100
    _, other_radius, other_scores, other_best = tune(changed, parts)
    assert radius == other_radius
    assert scores == other_scores
    assert best == other_best


def test_partition_overlap_rejected(data):
    parts = split_groups(data)
    parts["test"].append(parts["fit"][0])
    with pytest.raises(ValueError, match="Overlapping"):
        check_partitions(data, parts)


def test_assess_reports_coverage(data):
    parts = split_groups(data)
    model, radius, _, _ = tune(data, parts)
    result = assess(model, radius, data)
    assert np.isfinite(result["mean_absolute_log_error"])
    assert 0 <= result["row_coverage"] <= 1
    assert 0 <= result["group_coverage"] <= 1
    assert result["interval_factor"] >= 1
