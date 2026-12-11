import pytest

from helios.core.workload import (
    Workload,
    WorkloadType,
)
from helios.scheduler.policies import Policy, Scheduler
from helios.simulator.estimator import estimate_execution
from helios.simulator.workers import generate_workers


@pytest.fixture
def workers():
    return generate_workers(count=30, seed=42)


@pytest.fixture
def workload():
    return Workload(
        workload_id="JOB-001",
        name="Training Task",
        workload_type=WorkloadType.NEURAL_NETWORK_TRAINING,
        work_units=10000,
        required_ram_mb=1024,
        deadline_seconds=1000,
    )


def test_fastest_policy(workers, workload):
    result = Scheduler(Policy.FASTEST).select(workers, workload, 0)

    estimates = [estimate_execution(w, workload) for w in workers]

    assert result.runtime_seconds == min(e.runtime_seconds for e in estimates)


def test_minimum_energy(workers, workload):
    result = Scheduler(Policy.MIN_ENERGY).select(workers, workload, 0)

    estimates = [estimate_execution(w, workload) for w in workers]

    assert result.energy_kwh == min(e.energy_kwh for e in estimates)


def test_minimum_carbon(workers, workload):
    result = Scheduler(Policy.MIN_CARBON).select(workers, workload, 0)

    estimates = [estimate_execution(w, workload) for w in workers]

    assert result.emissions_grams == min(e.emissions_grams for e in estimates)


def test_balanced_policy(workers, workload):
    result = Scheduler(Policy.BALANCED).select(workers, workload, 0)

    assert result is not None
    assert result.meets_deadline


def test_random_reproducibility(workers, workload):
    first = Scheduler(Policy.RANDOM, seed=42)
    second = Scheduler(Policy.RANDOM, seed=42)

    assert first.select(workers, workload, 0) == second.select(workers, workload, 0)


def test_round_robin(workers, workload):
    scheduler = Scheduler(Policy.ROUND_ROBIN)

    first = scheduler.select(workers, workload, 0)
    second = scheduler.select(workers, workload, 0)

    assert first.worker_id != second.worker_id


def test_empty_network(workload):
    assert Scheduler().select([], workload, 0) is None


def test_impossible_deadline(workers, workload):
    result = Scheduler().select(
        workers,
        workload,
        workload.deadline_seconds,
    )

    assert result is None
