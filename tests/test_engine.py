import pytest

from helios.core.worker import Worker
from helios.core.workload import Workload, WorkloadType
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def make_worker(worker_id="NODE-001", reliability=1.0):
    return Worker(
        worker_id=worker_id,
        name="Test Computer",
        region="Hyderabad",
        cpu_cores=8,
        available_ram_mb=8192,
        cpu_speed=100,
        estimated_power_watts=100,
        carbon_intensity=650,
        reliability=reliability,
    )


def make_job(workload_id="JOB-001", deadline=100):
    return Workload(
        workload_id=workload_id,
        name="Test Workload",
        workload_type=WorkloadType.MATRIX_MULTIPLICATION,
        work_units=1000,
        required_ram_mb=1024,
        deadline_seconds=deadline,
    )


def test_single_worker_execution():
    result = run_simulation(
        [make_worker()],
        [make_job()],
    )

    assert result.metrics()["completed"] == 1
    assert result.jobs[0].finished_seconds == 10


def test_worker_reservation():
    result = run_simulation(
        [make_worker()],
        [
            make_job("JOB-001"),
            make_job("JOB-002"),
        ],
    )

    assert result.jobs[0].finished_seconds == 10
    assert result.jobs[1].finished_seconds == 20


def test_concurrent_execution():
    result = run_simulation(
        [
            make_worker("NODE-001"),
            make_worker("NODE-002"),
        ],
        [
            make_job("JOB-001"),
            make_job("JOB-002"),
        ],
    )

    assert result.jobs[0].finished_seconds == 10
    assert result.jobs[1].finished_seconds == 10


def test_waiting_job_expires():
    result = run_simulation(
        [make_worker()],
        [
            make_job("JOB-001", deadline=15),
            make_job("JOB-002", deadline=15),
        ],
    )

    assert result.metrics()["completed"] == 1
    assert result.metrics()["expired"] == 1


def test_no_workers():
    result = run_simulation(
        [],
        [make_job()],
    )

    assert result.metrics()["expired"] == 1
    assert result.metrics()["energy_kwh"] == 0


def test_failure_accounting():
    result = run_simulation(
        [make_worker(reliability=0.0)],
        [make_job()],
        simulate_failures=True,
        max_attempts=2,
    )

    metrics = result.metrics()

    assert metrics["failed"] == 1
    assert metrics["failed_attempts"] == 2
    assert metrics["execution_attempts"] == 2

    assert metrics["energy_kwh"] == pytest.approx(100 * 20 / 3_600_000)


def test_retry_on_another_worker():
    result = run_simulation(
        [
            make_worker("NODE-001", reliability=0.0),
            make_worker("NODE-002", reliability=1.0),
        ],
        [make_job()],
        policy=Policy.ROUND_ROBIN,
        simulate_failures=True,
    )

    assert result.metrics()["completed"] == 1
    assert result.metrics()["failed_attempts"] == 1
    assert result.jobs[0].attempt_count == 2


def test_completion_at_deadline():
    result = run_simulation(
        [make_worker()],
        [make_job(deadline=10)],
    )

    assert result.metrics()["deadline_success_rate"] == 1


def test_simulation_reproducibility():
    workers = generate_workers(seed=42)
    workloads = generate_workloads(count=100, seed=42)

    first = run_simulation(
        workers,
        workloads,
        seed=42,
        simulate_failures=True,
    )

    second = run_simulation(
        workers,
        workloads,
        seed=42,
        simulate_failures=True,
    )

    assert first == second


def test_empty_workload_queue():
    result = run_simulation([make_worker()], [])

    assert result.metrics()["submitted"] == 0
    assert result.metrics()["energy_kwh"] == 0
    assert result.metrics()["makespan_seconds"] == 0
