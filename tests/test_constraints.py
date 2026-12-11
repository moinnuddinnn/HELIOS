import pytest

from helios.core.worker import Worker, WorkerStatus
from helios.core.workload import Accelerator, Workload, WorkloadType
from helios.scheduler.constraints import (
    eligible_workers,
    is_eligible,
    rejection_reasons,
)


@pytest.fixture
def worker_data():
    return {
        "worker_id": "NODE-001",
        "name": "Test Worker",
        "region": "India",
        "cpu_cores": 8,
        "available_ram_mb": 8192,
        "cpu_speed": 100,
        "estimated_power_watts": 65,
        "carbon_intensity": 600,
    }


@pytest.fixture
def workload_data():
    return {
        "workload_id": "JOB-001",
        "name": "Training Job",
        "workload_type": WorkloadType.NEURAL_NETWORK_TRAINING,
        "work_units": 10000,
        "required_cpu_cores": 4,
        "required_ram_mb": 4096,
        "deadline_seconds": 3600,
    }


def test_eligible_worker(worker_data, workload_data):
    worker = Worker(**worker_data)
    workload = Workload(**workload_data)

    assert is_eligible(worker, workload)


def test_insufficient_ram(worker_data, workload_data):
    worker_data["available_ram_mb"] = 1024

    worker = Worker(**worker_data)
    workload = Workload(**workload_data)

    assert not is_eligible(worker, workload)
    assert "Insufficient RAM" in rejection_reasons(worker, workload)


def test_insufficient_cpu(worker_data, workload_data):
    worker_data["cpu_cores"] = 2

    worker = Worker(**worker_data)
    workload = Workload(**workload_data)

    assert not is_eligible(worker, workload)


def test_offline_worker(worker_data, workload_data):
    worker = Worker(
        **worker_data,
        status=WorkerStatus.OFFLINE,
    )
    workload = Workload(**workload_data)

    assert not is_eligible(worker, workload)


def test_gpu_required(worker_data, workload_data):
    worker = Worker(**worker_data)

    workload = Workload(
        **workload_data,
        accelerator=Accelerator.GPU,
        required_gpu_memory_mb=4096,
    )

    assert not is_eligible(worker, workload)


def test_gpu_eligible(worker_data, workload_data):
    worker = Worker(
        **worker_data,
        gpu_speed=500,
        available_gpu_memory_mb=8192,
    )

    workload = Workload(
        **workload_data,
        accelerator=Accelerator.GPU,
        required_gpu_memory_mb=4096,
    )

    assert is_eligible(worker, workload)


def test_insufficient_gpu_memory(worker_data, workload_data):
    worker = Worker(
        **worker_data,
        gpu_speed=500,
        available_gpu_memory_mb=2048,
    )

    workload = Workload(
        **workload_data,
        accelerator=Accelerator.GPU,
        required_gpu_memory_mb=4096,
    )

    assert not is_eligible(worker, workload)


def test_filter_workers(worker_data, workload_data):
    worker_a = Worker(**worker_data)

    worker_data["worker_id"] = "NODE-002"
    worker_data["available_ram_mb"] = 1024

    worker_b = Worker(**worker_data)

    workload = Workload(**workload_data)

    result = eligible_workers(
        [worker_a, worker_b],
        workload,
    )

    assert len(result) == 1
    assert result[0].worker_id == "NODE-001"


def test_no_eligible_workers(workload_data):
    workload = Workload(**workload_data)

    assert eligible_workers([], workload) == []
