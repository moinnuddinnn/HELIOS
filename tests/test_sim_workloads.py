import pytest

from helios.core.workload import Accelerator
from helios.simulator.workloads import generate_workloads


def test_workload_count():
    assert len(generate_workloads()) == 100


def test_unique_ids():
    workloads = generate_workloads()

    assert len({w.workload_id for w in workloads}) == 100


def test_reproducibility():
    assert generate_workloads(seed=42) == generate_workloads(seed=42)


def test_different_seeds():
    assert generate_workloads(seed=42) != generate_workloads(seed=43)


def test_arrival_order():
    arrivals = [w.arrival_seconds for w in generate_workloads()]

    assert arrivals == sorted(arrivals)


def test_valid_deadlines():
    assert all(w.deadline_seconds > w.arrival_seconds for w in generate_workloads())


def test_gpu_requirements():
    workloads = generate_workloads()

    for workload in workloads:
        if workload.accelerator == Accelerator.GPU:
            assert workload.required_gpu_memory_mb > 0
        else:
            assert workload.required_gpu_memory_mb == 0


def test_invalid_count():
    with pytest.raises(ValueError):
        generate_workloads(count=-1)
