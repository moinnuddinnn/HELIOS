import pytest
from pydantic import ValidationError

from helios.core.workload import (
    Accelerator,
    Workload,
    WorkloadType,
)


@pytest.fixture
def workload_data():
    return {
        "workload_id": "JOB-001",
        "name": "Neural Network Training",
        "workload_type": WorkloadType.NEURAL_NETWORK_TRAINING,
        "work_units": 10000,
        "required_cpu_cores": 2,
        "required_ram_mb": 2048,
        "arrival_seconds": 100,
        "deadline_seconds": 1000,
    }


def test_workload_creation(workload_data):
    workload = Workload(**workload_data)

    assert workload.workload_id == "JOB-001"
    assert workload.accelerator == Accelerator.CPU


def test_time_budget(workload_data):
    workload = Workload(**workload_data)

    assert workload.time_budget_seconds == 900


def test_gpu_workload(workload_data):
    workload = Workload(
        **workload_data,
        accelerator=Accelerator.GPU,
        required_gpu_memory_mb=4096,
    )

    assert workload.accelerator == Accelerator.GPU


def test_invalid_deadline(workload_data):
    workload_data["deadline_seconds"] = 50

    with pytest.raises(ValidationError):
        Workload(**workload_data)


def test_invalid_work_units(workload_data):
    workload_data["work_units"] = -100

    with pytest.raises(ValidationError):
        Workload(**workload_data)


def test_gpu_memory_required(workload_data):
    with pytest.raises(ValidationError):
        Workload(
            **workload_data,
            accelerator=Accelerator.GPU,
        )


def test_cpu_gpu_memory_conflict(workload_data):
    with pytest.raises(ValidationError):
        Workload(
            **workload_data,
            required_gpu_memory_mb=4096,
        )


def test_invalid_ram(workload_data):
    workload_data["required_ram_mb"] = 0

    with pytest.raises(ValidationError):
        Workload(**workload_data)
