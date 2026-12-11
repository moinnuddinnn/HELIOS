"""Grouped evaluation of runtime predictors on calibrated benchmark observations."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

KINDS = (
    "matrix_multiply",
    "train_mlp",
    "train_random_forest",
    "train_svm",
    "fft",
    "convolution",
)
GROUP = ["workload_type", "size", "iterations"]
HARDWARE = ["worker_id", "cpu_model", "logical_cores", "total_ram_mb"]
INPUTS = [*GROUP, "threads", "complexity_proxy"]


def load_dataset(path: Path):
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if not manifest.get("complete") or manifest.get("csv_sha256") != sha:
        raise ValueError("Dataset manifest incomplete or checksum mismatch")
    frame = pd.read_csv(path)
    if len(frame) != manifest["observations"]:
        raise ValueError("Manifest observation count mismatch")
    validate(frame)
    return frame, sha


def validate(frame):
    required = {
        *INPUTS,
        *HARDWARE,
        "repetition",
        "runtime_seconds",
        "data_origin",
        "runtime_origin",
    }
    if not required <= set(frame) or frame.empty:
        raise ValueError("Missing required benchmark fields")
    if (
        frame[HARDWARE].isna().any().any()
        or len(frame[HARDWARE].drop_duplicates()) != 1
    ):
        raise ValueError("Expected exactly one identified hardware profile")
    if set(frame.workload_type) != set(KINDS):
        raise ValueError("Expected all six workload categories")
    if set(frame.data_origin) != {"LOCAL_BENCHMARK_V2"} or set(
        frame.runtime_origin
    ) != {"MEASURED_BATCH_WALL_CLOCK_PER_INVOCATION"}:
        raise ValueError("Only measured v2 runtimes are accepted")
    values = frame[
        [
            "size",
            "iterations",
            "threads",
            "complexity_proxy",
            "runtime_seconds",
            "repetition",
        ]
    ].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Nonpositive or nonfinite benchmark values")
    ints = frame[["size", "iterations", "threads", "repetition"]].to_numpy(float)
    if not np.equal(ints, np.floor(ints)).all():
        raise ValueError("Expected integer configuration values")
    if frame.duplicated([*GROUP, "threads", "repetition"]).any():
        raise ValueError("Duplicate benchmark observation")
    if frame.groupby([*GROUP, "threads"])["complexity_proxy"].nunique().max() != 1:
        raise ValueError("Inconsistent complexity proxy")


def group_ids(frame):
    return frame[GROUP].astype(str).agg(":".join, axis=1)


def split_groups(frame, seed=42):
    """Each workload contributes four fit, two calibration and two test groups."""
    rng = np.random.default_rng(seed)
    groups = group_ids(frame)
    partitions = {name: [] for name in ("fit", "calibration", "test")}
    for kind in KINDS:
        keys = sorted(set(groups[frame.workload_type == kind]))
        if len(keys) != 8:
            raise ValueError("Expected eight size/iteration groups per workload")
        keys = rng.permutation(keys).tolist()
        for name, subset in zip(
            partitions, (keys[:4], keys[4:6], keys[6:]), strict=True
        ):
            partitions[name].extend(subset)
    return partitions


def cv_folds(frame, seed=42):
    rng = np.random.default_rng(seed)
    groups = group_ids(frame)
    folds = [[] for _ in range(4)]
    for kind in KINDS:
        keys = sorted(set(groups[frame.workload_type == kind]))
        if len(keys) != 4:
            raise ValueError("Expected four training groups per workload")
        for fold, key in zip(folds, rng.permutation(keys), strict=True):
            fold.append(key)
    for fold in folds:
        mask = groups.isin(fold)
        yield frame.loc[~mask], frame.loc[mask]


def features(frame):
    """Only pre-execution inputs; interactions allow workload-specific slopes."""
    kind = frame.workload_type.to_numpy()
    indicators = np.column_stack([kind == name for name in KINDS]).astype(float)
    if not (indicators.sum(axis=1) == 1).all():
        raise ValueError("Unsupported workload type")
    values = frame[["size", "iterations", "threads", "complexity_proxy"]].to_numpy(
        float
    )
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid prediction features")
    logs = np.log(values)
    interactions = (indicators[:, :, None] * logs[:, None, :]).reshape(len(frame), -1)
    return np.column_stack((indicators, logs, interactions))


class Median:
    def __init__(self, grouped=False):
        self.grouped = grouped

    def fit(self, frame):
        self.global_log = float(np.log(frame.runtime_seconds.median()))
        self.table = {
            key: float(np.log(value))
            for key, value in frame.groupby(["workload_type", "threads"])
            .runtime_seconds.median()
            .items()
        }
        return self

    def predict_log(self, frame):
        return np.array(
            [
                self.table.get((row.workload_type, row.threads), self.global_log)
                if self.grouped
                else self.global_log
                for row in frame.itertuples()
            ]
        )


class TorchMLP:
    """CPU neural network; fixed epochs, no holdout or calibration data in training."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, x, y):
        import torch
        from torch import nn

        self.scaler = StandardScaler().fit(x)
        self.y_mean = float(y.mean())
        self.y_std = max(float(y.std()), 1e-8)
        a = torch.tensor(self.scaler.transform(x), dtype=torch.float32)
        b = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32).reshape(
            -1, 1
        )
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                model = nn.Sequential(
                    nn.Linear(a.shape[1], 64),
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 1),
                )
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=0.005, weight_decay=0.01
                )
                for _ in range(200):
                    optimizer.zero_grad()
                    loss = nn.functional.mse_loss(model(a), b)
                    loss.backward()
                    optimizer.step()
                self.weights = [
                    p.detach().cpu().numpy().copy() for p in model.parameters()
                ]
        finally:
            torch.set_num_threads(old_threads)
        return self

    def predict(self, x):
        # NumPy inference avoids requiring torch to load the trained predictor.
        a = self.scaler.transform(x)
        for index in range(0, len(self.weights), 2):
            a = a @ self.weights[index].T + self.weights[index + 1]
            if index < len(self.weights) - 2:
                a = np.maximum(a, 0)
        return a.ravel() * self.y_std + self.y_mean


class Model:
    def __init__(self, name, seed):
        self.name = name
        self.seed = seed

    def fit(self, frame):
        x = features(frame)
        y = np.log(frame.runtime_seconds.to_numpy(float))
        if self.name == "complexity_ridge":
            self.scaler = StandardScaler().fit(x)
            x = self.scaler.transform(x)
            self.estimator = Ridge(alpha=2.0)
        elif self.name == "random_forest":
            self.estimator = RandomForestRegressor(
                n_estimators=100, min_samples_leaf=4, random_state=self.seed, n_jobs=1
            )
        elif self.name == "hist_gradient_boosting":
            self.estimator = HistGradientBoostingRegressor(
                max_iter=100,
                max_leaf_nodes=15,
                min_samples_leaf=12,
                l2_regularization=1,
                random_state=self.seed,
            )
        elif self.name == "torch_mlp":
            self.estimator = TorchMLP(self.seed)
        elif self.name == "xgboost":
            from xgboost import XGBRegressor

            self.estimator = XGBRegressor(
                n_estimators=120,
                max_depth=3,
                learning_rate=0.05,
                n_jobs=1,
                random_state=self.seed,
            )
        else:
            raise ValueError("Unknown model")
        self.estimator.fit(x, y)
        return self

    def predict_log(self, frame):
        x = features(frame)
        if self.name == "complexity_ridge":
            x = self.scaler.transform(x)
        return self.estimator.predict(x)


def make_model(name, seed):
    if name in {"global_median", "workload_thread_median"}:
        return Median(grouped=name == "workload_thread_median")
    return Model(name, seed)


def metrics(actual, log_prediction):
    actual = np.asarray(actual, dtype=float)
    pred = np.exp(log_prediction)
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError("Invalid model predictions")
    error = pred - actual
    log_error = np.abs(np.log(actual) - log_prediction)
    return {
        "mae_seconds": float(np.mean(np.abs(error))),
        "rmse_seconds": float(np.sqrt(np.mean(error**2))),
        "mape_percent": float(100 * np.mean(np.abs(error) / actual)),
        "median_ape_percent": float(100 * np.median(np.abs(error) / actual)),
        "mean_absolute_log_error": float(np.mean(log_error)),
        "geometric_mean_error_factor": float(np.exp(np.mean(log_error))),
    }


def calibrate_interval(frame, prediction, coverage=0.9):
    """Order statistic of maximum absolute log residual per calibration group."""
    if not 0 < coverage < 1:
        raise ValueError("Invalid coverage")
    errors = pd.DataFrame(
        {
            "group": group_ids(frame).to_numpy(),
            "error": np.abs(np.log(frame.runtime_seconds.to_numpy(float)) - prediction),
        }
    )
    scores = np.sort(errors.groupby("group").error.max().to_numpy())
    rank = math.ceil((len(scores) + 1) * coverage)
    if rank > len(scores):
        raise ValueError("Too few calibration groups for finite interval")
    return float(scores[rank - 1])


def evaluate(frame, seed=42, optional=True):
    validate(frame)
    groups = group_ids(frame)
    parts = split_groups(frame, seed)
    fit, cal, test = (
        frame.loc[groups.isin(parts[name])] for name in ("fit", "calibration", "test")
    )
    names = [
        "global_median",
        "workload_thread_median",
        "complexity_ridge",
        "random_forest",
        "hist_gradient_boosting",
    ]
    if optional and importlib.util.find_spec("torch") is not None:
        names.append("torch_mlp")
    if optional and importlib.util.find_spec("xgboost") is not None:
        names.append("xgboost")
    scores = {}
    with threadpool_limits(limits=1):
        for name in names:
            records = []
            for train, val in cv_folds(fit, seed):
                model = make_model(name, seed).fit(train)
                records.append(metrics(val.runtime_seconds, model.predict_log(val)))
            scores[name] = {
                key: float(np.mean([row[key] for row in records])) for key in records[0]
            }
            print(
                f"CV {name}: log MAE={scores[name]['mean_absolute_log_error']:.4f}",
                flush=True,
            )
        selected = min(names, key=lambda name: scores[name]["mean_absolute_log_error"])
        model = make_model(selected, seed).fit(fit)
        cal_pred = model.predict_log(cal)
        radius = calibrate_interval(cal, cal_pred)
        test_pred = model.predict_log(test)
        baseline = make_model("workload_thread_median", seed).fit(fit)
        global_baseline = make_model("global_median", seed).fit(fit)
        baseline_pred = baseline.predict_log(test)
        global_pred = global_baseline.predict_log(test)
    inside = np.abs(np.log(test.runtime_seconds.to_numpy(float)) - test_pred) <= radius
    covered = (
        pd.DataFrame({"group": group_ids(test).to_numpy(), "inside": inside})
        .groupby("group")
        .inside.all()
    )
    profile = frame[HARDWARE].iloc[0].to_dict()
    catalog = frame[INPUTS].drop_duplicates().to_dict("records")
    bundle = {
        "schema_version": 2,
        "model": model,
        "selected_model": selected,
        "profile": profile,
        "catalog": catalog,
        "interval_log_radius": radius,
        "partitions": parts,
    }
    report = {
        "schema_version": 2,
        "data_origin": "LOCAL_BENCHMARK_V2",
        "seed": seed,
        "observations": len(frame),
        "hardware_profile": profile,
        "partition_rows": {"fit": len(fit), "calibration": len(cal), "test": len(test)},
        "partitions": parts,
        "selection_metric": "mean_absolute_log_error",
        "cross_validation": scores,
        "selected_model": selected,
        "holdout_metrics": metrics(test.runtime_seconds, test_pred),
        "holdout_grouped_median": metrics(test.runtime_seconds, baseline_pred),
        "holdout_global_median": metrics(test.runtime_seconds, global_pred),
        "per_workload_holdout": {
            kind: metrics(
                test.runtime_seconds.to_numpy()[test.workload_type == kind],
                test_pred[test.workload_type == kind],
            )
            for kind in KINDS
        },
        "interval": {
            "nominal_coverage": 0.9,
            "calibration_groups": len(parts["calibration"]),
            "multiplicative_factor": math.exp(radius),
            "holdout_row_coverage": float(inside.mean()),
            "holdout_group_coverage": float(covered.mean()),
        },
        "energy_status": "NOT_TRAINED_IN_V2",
        "limitations": [
            "Single hardware profile; no cross-device validation",
            "Group holdout includes unseen size/iteration pairs, not unseen workload types",
            "Group-calibrated intervals are empirical; small stratified calibration set does not establish unconditional 90% coverage",
            "Predictions concern warmed benchmark invocation runtime, not network completion time",
        ],
    }
    return bundle, report


def predict(bundle, worker_id, workload_type, size, iterations, threads):
    if bundle["schema_version"] != 2 or worker_id != bundle["profile"]["worker_id"]:
        raise ValueError("Unsupported worker profile or bundle version")
    matches = [
        row
        for row in bundle["catalog"]
        if (row["workload_type"], row["size"], row["iterations"], row["threads"])
        == (workload_type, size, iterations, threads)
    ]
    if len(matches) != 1:
        raise ValueError("Configuration outside the benchmark catalog")
    key = f"{workload_type}:{size}:{iterations}"
    partition = next(
        name for name, groups in bundle["partitions"].items() if key in groups
    )
    with threadpool_limits(limits=1):
        log_value = float(bundle["model"].predict_log(pd.DataFrame(matches))[0])
    radius = bundle["interval_log_radius"]
    return {
        "data_origin": "MODEL_PREDICTION_V2",
        "worker_id": worker_id,
        "workload_type": workload_type,
        "size": size,
        "iterations": iterations,
        "threads": threads,
        "model": bundle["selected_model"],
        "configuration_partition": partition,
        "runtime_seconds": math.exp(log_value),
        "lower_seconds": math.exp(log_value - radius),
        "upper_seconds": math.exp(log_value + radius),
        "interval_kind": "EMPIRICAL_GROUP_CALIBRATED_90_PERCENT_TARGET",
        "energy_joules": None,
    }
