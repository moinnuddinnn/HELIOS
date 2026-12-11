"""Validated features for computational workload prediction."""

import random
from pathlib import Path

import numpy as np
import pandas as pd

from helios.benchmark.workloads import WORKLOAD_TYPES

CATEGORICAL_FEATURES = [
    "worker_id",
    "cpu_model",
    "workload_type",
]

NUMERIC_FEATURES = [
    "logical_cores",
    "total_ram_mb",
    "size",
    "iterations",
    "threads",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

RUNTIME_TARGET = "runtime_seconds"
ENERGY_TARGET = "energy_joules"

GROUP_COLUMNS = [
    "workload_type",
    "size",
    "iterations",
]


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate information available before execution."""

    missing = set(FEATURES) - set(frame.columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    result = frame[FEATURES].copy()

    for column in CATEGORICAL_FEATURES:
        if result[column].isna().any():
            raise ValueError(f"Missing categorical values: {column}")

        result[column] = result[column].astype(str).str.strip()

        if result[column].eq("").any():
            raise ValueError(f"Empty categorical values: {column}")

    if not result["workload_type"].isin(WORKLOAD_TYPES).all():
        raise ValueError("Unsupported workload type")

    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(result[column], errors="raise")

        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid numeric feature: {column}")

        result[column] = values

    if (result["threads"] > result["logical_cores"]).any():
        raise ValueError("Thread count exceeds logical CPU cores")

    return result


def load_benchmarks(path: str | Path) -> pd.DataFrame:
    """Load and validate the physical benchmark dataset."""

    frame = pd.read_csv(path)

    if frame.empty:
        raise ValueError("Benchmark dataset is empty")

    features = validate_features(frame)

    for column in FEATURES:
        frame[column] = features[column]

    if RUNTIME_TARGET not in frame:
        raise ValueError("Runtime target is missing")

    runtime = pd.to_numeric(
        frame[RUNTIME_TARGET],
        errors="raise",
    )

    if not np.isfinite(runtime).all() or (runtime <= 0).any():
        raise ValueError("Runtime must be finite and positive")

    frame[RUNTIME_TARGET] = runtime

    return frame.reset_index(drop=True)


def configuration_groups(frame: pd.DataFrame) -> pd.Series:
    """Group repeated observations of the same workload."""

    return frame[GROUP_COLUMNS].astype(str).agg("|".join, axis=1)


def grouped_holdout(
    frame: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out complete workload configurations."""

    groups = configuration_groups(frame)

    rng = random.Random(seed)
    test_groups = set()

    for _, subset in frame.groupby("workload_type"):
        available = sorted(groups.loc[subset.index].unique())

        if len(available) < 3:
            raise ValueError("Each workload requires at least three configurations")

        test_groups.add(rng.choice(available))

    mask = groups.isin(test_groups)

    return (
        frame.loc[~mask].reset_index(drop=True),
        frame.loc[mask].reset_index(drop=True),
    )


def measured_energy_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only supported hardware energy measurements."""

    required = {
        ENERGY_TARGET,
        "energy_method",
        "energy_scope",
    }

    if not required.issubset(frame.columns):
        return frame.iloc[0:0].copy()

    energy = pd.to_numeric(
        frame[ENERGY_TARGET],
        errors="coerce",
    )

    valid = (
        frame["energy_method"].eq("INTEL_RAPL_PACKAGE")
        & frame["energy_scope"].eq("single_cpu_package")
        & np.isfinite(energy)
        & energy.gt(0)
    )

    result = frame.loc[valid].copy()
    result[ENERGY_TARGET] = energy.loc[valid]

    return result.reset_index(drop=True)
