"""Predict and rank computational execution configurations."""

import math

import pandas as pd

from helios.benchmark.telemetry import estimate_energy
from helios.prediction.features import validate_features
from helios.prediction.training import predict_positive


def within_support(request: dict, support: list[dict]) -> bool:
    """Check whether a prediction is within observed model support."""

    return any(
        request["worker_id"] == entry["worker_id"]
        and request["workload_type"] == entry["workload_type"]
        and request["cpu_model"] in entry["cpu_models"]
        and request["logical_cores"] in entry["logical_cores"]
        and entry["size_min"] <= request["size"] <= entry["size_max"]
        and entry["iterations_min"] <= request["iterations"] <= entry["iterations_max"]
        and request["threads"] in entry["threads"]
        for entry in support
    )


def predict_workload(
    bundle: dict,
    request: dict,
    assumed_power_watts: float | None = None,
    carbon_intensity: float | None = None,
) -> dict:
    """Predict runtime and conditionally estimate energy."""

    if bundle.get("schema_version") != 1:
        raise ValueError("Unsupported prediction bundle")

    features = validate_features(pd.DataFrame([request]))

    if not within_support(
        request,
        bundle["runtime_support"],
    ):
        raise ValueError(
            "Unobserved hardware or out-of-range workload. "
            "Collect additional benchmarks first."
        )

    runtime = float(
        predict_positive(
            bundle["runtime_model"],
            features,
        )[0]
    )

    energy = None
    method = "UNAVAILABLE"

    if bundle["energy_model"] is not None and within_support(
        request,
        bundle["energy_support"],
    ):
        energy = float(
            predict_positive(
                bundle["energy_model"],
                features,
            )[0]
        )

        method = "ML_PREDICTED_RAPL_PACKAGE"

    else:
        reading = estimate_energy(
            runtime,
            assumed_power_watts,
        )

        energy = reading.joules
        method = reading.method

    emissions = None

    if carbon_intensity is not None:
        if not math.isfinite(carbon_intensity) or carbon_intensity < 0:
            raise ValueError("Invalid carbon intensity")

        if energy is not None:
            emissions = energy / 3_600_000 * carbon_intensity

    return {
        "worker_id": request["worker_id"],
        "workload_type": request["workload_type"],
        "size": request["size"],
        "iterations": request["iterations"],
        "threads": request["threads"],
        "predicted_runtime_seconds": runtime,
        "predicted_energy_joules": energy,
        "predicted_emissions_grams": emissions,
        "energy_method": method,
        "carbon_intensity_g_per_kwh": carbon_intensity,
        "data_origin": "MODEL_PREDICTION",
    }


def rank_configurations(
    bundle: dict,
    requests: list[dict],
    mode: str = "fastest",
    assumed_power_watts: float | None = None,
    carbon_intensity: float | None = None,
) -> list[dict]:
    """Rank supported computational configurations."""

    objectives = {
        "fastest": "predicted_runtime_seconds",
        "energy": "predicted_energy_joules",
        "carbon": "predicted_emissions_grams",
    }

    if mode not in objectives:
        raise ValueError("Unknown scheduling mode")

    if not requests:
        raise ValueError("No configurations supplied")

    workload_specs = {
        (
            request["workload_type"],
            request["size"],
            request["iterations"],
        )
        for request in requests
    }

    if len(workload_specs) != 1:
        raise ValueError("Compare equivalent workloads only")

    predictions = [
        predict_workload(
            bundle,
            request,
            assumed_power_watts,
            carbon_intensity,
        )
        for request in requests
    ]

    objective = objectives[mode]

    if any(prediction[objective] is None for prediction in predictions):
        raise ValueError("Requested scheduling metric is unavailable")

    methods = {prediction["energy_method"] for prediction in predictions}

    if mode != "fastest" and len(methods) > 1:
        raise ValueError("Cannot compare incompatible energy methods")

    return sorted(
        predictions,
        key=lambda prediction: prediction[objective],
    )
