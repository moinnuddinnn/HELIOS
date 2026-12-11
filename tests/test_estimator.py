import pytest

from helios.core.workload import (
    Accelerator,
    Workload,
    WorkloadType,
)
from helios.simulator.estimator import estimate_execution
from helios.simulator.workers import generate_workers


@pytest.fixture
def workload():
    return Workload(
        workload_id="JOB-001",
        name="Test Training",
        workload_type=WorkloadType.NEURAL_NETWORK_TRAINING,
        work_units=10000,
        required_ram_mb=1024,
        deadline_seconds=1000,
    )


def test_positive_runtime(workload):
    worker = generate_workers()[0]
    estimate = estimate_execution(worker, workload)

    assert estimate.runtime_seconds > 0


def test_runtime_calculation(workload):
    worker = generate_workers()[0]
    estimate = estimate_execution(worker, workload)

    assert estimate.runtime_seconds == pytest.approx(
        workload.work_units / worker.cpu_speed
    )


def test_energy_calculation(workload):
    worker = generate_workers()[0]
    estimate = estimate_execution(worker, workload)

    expected = worker.estimated_power_watts * estimate.runtime_seconds / 3_600_000

    assert estimate.energy_kwh == pytest.approx(expected)


def test_positive_emissions(workload):
    worker = generate_workers()[0]
    estimate = estimate_execution(worker, workload)

    assert estimate.emissions_grams > 0


def test_deadline_violation(workload):
    worker = generate_workers()[0]

    estimate = estimate_execution(
        worker,
        workload,
        start_seconds=1000,
    )

    assert not estimate.meets_deadline


def test_incompatible_worker(workload):
    worker = generate_workers()[0]

    gpu_workload = Workload(
        **{
            **workload.model_dump(),
            "accelerator": Accelerator.GPU,
            "required_gpu_memory_mb": 4096,
        }
    )

    with pytest.raises(ValueError):
        estimate_execution(worker, gpu_workload)


def test_invalid_start(workload):
    worker = generate_workers()[0]

    with pytest.raises(ValueError):
        estimate_execution(
            worker,
            workload,
            start_seconds=-1,
        )
