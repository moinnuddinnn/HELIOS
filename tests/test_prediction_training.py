import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from helios.prediction.inference import (
    predict_workload,
    rank_configurations,
)
from helios.prediction.training import train_prediction_bundle


@pytest.fixture(scope="module")
def benchmark_frame():
    rows = []

    for size in [16, 32, 64, 128]:
        for threads in [1, 4]:
            for repeat in range(2):
                runtime = size / threads / 100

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
                        "runtime_seconds": (runtime + repeat * 0.001),
                        "energy_joules": None,
                        "energy_method": "UNAVAILABLE",
                        "energy_scope": "unknown",
                    }
                )

    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained(benchmark_frame):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "helios.prediction.training.candidate_models",
            lambda seed: {
                "median_baseline": DummyRegressor(strategy="median"),
                "linear_regression": LinearRegression(),
            },
        )

        return train_prediction_bundle(benchmark_frame)


@pytest.fixture
def workload_request(benchmark_frame):
    return benchmark_frame.iloc[0].to_dict()


def test_runtime_model_training(trained):
    bundle, report = trained

    assert bundle["runtime_model"] is not None

    assert report["runtime"]["holdout_observations"] > 0

    assert (
        report["runtime"]["selected_model"] in (report["runtime"]["cross_validation"])
    )


def test_missing_energy_model(trained):
    bundle, report = trained

    assert bundle["energy_model"] is None

    assert report["energy_status"] == ("SKIPPED_NO_HARDWARE_MEASUREMENTS")


def test_positive_runtime_prediction(trained, workload_request):
    bundle, _ = trained

    result = predict_workload(bundle, workload_request)

    assert result["predicted_runtime_seconds"] > 0

    assert result["predicted_energy_joules"] is None


def test_explicit_energy_estimation(trained, workload_request):
    bundle, _ = trained

    result = predict_workload(
        bundle,
        workload_request,
        assumed_power_watts=35,
        carbon_intensity=650,
    )

    assert result["predicted_energy_joules"] == pytest.approx(
        result["predicted_runtime_seconds"] * 35
    )

    assert result["predicted_emissions_grams"] > 0

    assert result["energy_method"] == ("ESTIMATED_CONSTANT_POWER")


def test_unseen_worker_rejected(trained, workload_request):
    bundle, _ = trained

    workload_request["worker_id"] = "UNKNOWN-WORKER"

    with pytest.raises(ValueError):
        predict_workload(bundle, workload_request)


def test_out_of_range_workload(trained, workload_request):
    bundle, _ = trained

    workload_request["size"] = 10000

    with pytest.raises(ValueError):
        predict_workload(bundle, workload_request)


def test_configuration_ranking(trained, workload_request):
    bundle, _ = trained

    requests = [
        {**workload_request, "threads": 1},
        {**workload_request, "threads": 4},
    ]

    results = rank_configurations(
        bundle,
        requests,
        mode="fastest",
    )

    assert len(results) == 2

    assert (
        results[0]["predicted_runtime_seconds"]
        <= results[1]["predicted_runtime_seconds"]
    )


def test_unavailable_energy_objective(trained, workload_request):
    bundle, _ = trained

    with pytest.raises(ValueError):
        rank_configurations(
            bundle,
            [workload_request],
            mode="energy",
        )


def test_measured_energy_training(benchmark_frame, monkeypatch):
    frame = benchmark_frame[benchmark_frame["size"] <= 64].copy()

    frame["energy_joules"] = frame["runtime_seconds"] * 30

    frame["energy_method"] = "INTEL_RAPL_PACKAGE"
    frame["energy_scope"] = "single_cpu_package"

    monkeypatch.setattr(
        "helios.prediction.training.candidate_models",
        lambda seed: {
            "median_baseline": DummyRegressor(strategy="median"),
        },
    )

    bundle, report = train_prediction_bundle(frame)

    assert bundle["energy_model"] is not None

    assert report["energy_status"] == ("TRAINED_ON_RAPL_PACKAGE_ENERGY")
