import pytest
from pydantic import ValidationError

from helios.core.worker import Worker, WorkerStatus


@pytest.fixture
def worker_data():
    return {
        "worker_id": "NODE-001",
        "name": "Test Laptop",
        "region": "India",
        "cpu_cores": 12,
        "available_ram_mb": 4096,
        "cpu_speed": 100.0,
        "estimated_power_watts": 35.0,
        "carbon_intensity": 650.0,
    }


def test_worker_creation(worker_data):
    worker = Worker(**worker_data)

    assert worker.worker_id == "NODE-001"
    assert worker.cpu_cores == 12
    assert worker.is_available


def test_cpu_only_worker(worker_data):
    worker = Worker(**worker_data)

    assert not worker.has_gpu


def test_gpu_worker(worker_data):
    worker = Worker(
        **worker_data,
        gpu_speed=500.0,
        available_gpu_memory_mb=8192,
    )

    assert worker.has_gpu


def test_offline_worker(worker_data):
    worker = Worker(
        **worker_data,
        status=WorkerStatus.OFFLINE,
    )

    assert not worker.is_available


def test_invalid_power(worker_data):
    worker_data["estimated_power_watts"] = -10

    with pytest.raises(ValidationError):
        Worker(**worker_data)


def test_invalid_reliability(worker_data):
    worker_data["reliability"] = 1.5

    with pytest.raises(ValidationError):
        Worker(**worker_data)


def test_negative_memory(worker_data):
    worker_data["available_ram_mb"] = -1024

    with pytest.raises(ValidationError):
        Worker(**worker_data)


def test_worker_serialization(worker_data):
    worker = Worker(**worker_data)

    serialized = worker.model_dump(mode="json")

    assert serialized["status"] == "available"
    assert serialized["worker_id"] == "NODE-001"
