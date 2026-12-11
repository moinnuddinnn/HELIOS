"""Train and evaluate HELIOS workload prediction models."""

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from helios.prediction.features import (
    CATEGORICAL_FEATURES,
    ENERGY_TARGET,
    FEATURES,
    NUMERIC_FEATURES,
    RUNTIME_TARGET,
    configuration_groups,
    grouped_holdout,
    measured_energy_rows,
)


def candidate_models(seed: int = 42) -> dict:
    """Return baseline and machine learning models."""

    return {
        "median_baseline": DummyRegressor(
            strategy="median",
        ),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
        "neural_network": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="lbfgs",
            alpha=0.01,
            max_iter=1000,
            random_state=seed,
        ),
    }


def make_pipeline(model) -> Pipeline:
    """Build leakage-safe preprocessing and regression."""

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ],
    )

    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("regression", clone(model)),
        ]
    )


def fit_model(model, frame, target):
    """Fit a model using logarithmic positive targets."""

    pipeline = make_pipeline(model)

    pipeline.fit(
        frame[FEATURES],
        np.log(frame[target].to_numpy(dtype=float)),
    )

    return pipeline


def predict_positive(model, frame):
    """Convert logarithmic predictions to positive quantities."""

    values = np.exp(model.predict(frame[FEATURES]))

    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Model produced invalid predictions")

    return values


def regression_metrics(actual, predicted) -> dict:
    """Calculate regression errors in original target units."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = predicted - actual

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mape_percent": float(np.mean(np.abs(errors / actual)) * 100),
    }


def model_support(frame) -> list[dict]:
    """Describe the hardware and workload range observed in training."""

    support = []

    for (worker_id, kind), group in frame.groupby(["worker_id", "workload_type"]):
        support.append(
            {
                "worker_id": str(worker_id),
                "workload_type": str(kind),
                "cpu_models": sorted(group["cpu_model"].unique().tolist()),
                "logical_cores": sorted(
                    int(value) for value in group["logical_cores"].unique()
                ),
                "size_min": int(group["size"].min()),
                "size_max": int(group["size"].max()),
                "iterations_min": int(group["iterations"].min()),
                "iterations_max": int(group["iterations"].max()),
                "threads": sorted(int(value) for value in group["threads"].unique()),
            }
        )

    return support


def train_target(frame, target, seed=42):
    """Select a model using grouped cross-validation."""

    train, test = grouped_holdout(frame, seed=seed)

    groups = configuration_groups(train)

    cv = GroupKFold(n_splits=min(3, groups.nunique()))

    scores = {}
    models = candidate_models(seed)

    for name, model in models.items():
        fold_actual = []
        fold_predictions = []

        for train_idx, val_idx in cv.split(
            train,
            groups=groups,
        ):
            fold_train = train.iloc[train_idx]
            fold_val = train.iloc[val_idx]

            fitted = fit_model(
                model,
                fold_train,
                target,
            )

            predictions = predict_positive(
                fitted,
                fold_val,
            )

            fold_actual.extend(fold_val[target].to_numpy(dtype=float))

            fold_predictions.extend(predictions)

        scores[name] = regression_metrics(
            fold_actual,
            fold_predictions,
        )

    selected = min(
        scores,
        key=lambda name: scores[name]["mae"],
    )

    selected_model = fit_model(
        models[selected],
        train,
        target,
    )

    test_predictions = predict_positive(
        selected_model,
        test,
    )

    holdout_metrics = regression_metrics(
        test[target],
        test_predictions,
    )

    # Refit on all available observations for deployment.
    deployed = fit_model(
        models[selected],
        frame,
        target,
    )

    report = {
        "target": target,
        "observations": len(frame),
        "training_observations": len(train),
        "holdout_observations": len(test),
        "selection_method": "GROUPED_CV_MIN_MAE",
        "selected_model": selected,
        "cross_validation": scores,
        "holdout_metrics": holdout_metrics,
        "deployment_refit_observations": len(frame),
        "support": model_support(frame),
    }

    return deployed, report


def train_prediction_bundle(frame, seed=42):
    """Train runtime and, when justified, energy prediction."""

    runtime_model, runtime_report = train_target(
        frame,
        RUNTIME_TARGET,
        seed,
    )

    bundle = {
        "schema_version": 1,
        "runtime_model": runtime_model,
        "runtime_support": runtime_report["support"],
        "energy_model": None,
        "energy_support": [],
    }

    report = {
        "schema_version": 1,
        "seed": seed,
        "runtime": runtime_report,
        "energy": None,
    }

    measured = measured_energy_rows(frame)

    report["measured_energy_observations"] = len(measured)

    if measured.empty:
        report["energy_status"] = "SKIPPED_NO_HARDWARE_MEASUREMENTS"

        return bundle, report

    group_counts = (
        measured.assign(configuration=configuration_groups(measured))
        .groupby("workload_type")["configuration"]
        .nunique()
    )

    if (group_counts < 3).any():
        report["energy_status"] = "SKIPPED_INSUFFICIENT_CONFIGURATIONS"

        return bundle, report

    energy_model, energy_report = train_target(
        measured,
        ENERGY_TARGET,
        seed,
    )

    bundle["energy_model"] = energy_model
    bundle["energy_support"] = energy_report["support"]

    report["energy"] = energy_report
    report["energy_status"] = "TRAINED_ON_RAPL_PACKAGE_ENERGY"

    return bundle, report
