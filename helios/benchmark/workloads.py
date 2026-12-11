"""Actual CPU-compatible computational benchmark workloads."""

from collections.abc import Callable

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


WORKLOAD_TYPES = (
    "matrix_multiply",
    "train_mlp",
    "train_random_forest",
)


def prepare_workload(
    kind: str,
    size: int,
    iterations: int,
    threads: int = 1,
    seed: int = 42,
) -> Callable[[], dict]:
    """Prepare a reproducible computational benchmark."""

    if kind not in WORKLOAD_TYPES:
        raise ValueError(f"Unsupported workload: {kind}")

    if size <= 0 or iterations <= 0 or threads <= 0:
        raise ValueError("Parameters must be positive")

    if kind == "matrix_multiply":
        if size > 2048 or iterations > 100:
            raise ValueError("Matrix workload exceeds limits")

        rng = np.random.default_rng(seed)

        a = rng.random((size, size))
        b = rng.random((size, size))

        def execute_matrix():
            result = None

            for _ in range(iterations):
                result = a @ b

            return {
                "checksum": float(result.sum()),
                "accuracy": None,
            }

        return execute_matrix

    x, y = load_digits(return_X_y=True)
    x = x / 16.0

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    if kind == "train_mlp":
        if size > 128 or iterations > 50:
            raise ValueError("Neural workload exceeds limits")

        def execute_mlp():
            model = MLPClassifier(
                hidden_layer_sizes=(size,),
                activation="relu",
                solver="adam",
                random_state=seed,
                batch_size=64,
            )

            for _ in range(iterations):
                model.partial_fit(
                    x_train,
                    y_train,
                    classes=np.arange(10),
                )

            return {
                "checksum": None,
                "accuracy": float(model.score(x_test, y_test)),
            }

        return execute_mlp

    if size > 200 or iterations != 1:
        raise ValueError("Invalid Random Forest configuration")

    def execute_forest():
        model = RandomForestClassifier(
            n_estimators=size,
            random_state=seed,
            n_jobs=threads,
        )

        model.fit(x_train, y_train)

        return {
            "checksum": None,
            "accuracy": float(model.score(x_test, y_test)),
        }

    return execute_forest
