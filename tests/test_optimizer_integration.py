"""Exercise actual HELIOS hardware and workload contracts."""

from helios.optimization.model import solve, validate_plan
from helios.optimization.scheduling import catalog, rolling
from helios.simulator.estimator import estimate_execution
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def test_catalog_respects_actual_deadlines_and_resources():
    workers = generate_workers(5, seed=21)
    jobs = generate_workloads(5, seed=21)
    options = catalog(workers, jobs, 15)
    assert options
    for option in options:
        worker = next(w for w in workers if w.worker_id == option.worker)
        job = next(j for j in jobs if j.workload_id == option.job)
        estimate = estimate_execution(worker, job, option.start * 15)
        assert estimate.meets_deadline
        assert option.end * 15 >= estimate.completion_seconds - 1e-8
    validate_plan(solve(options).selected, options)


def test_rolling_both_policies_are_feasible():
    workers = generate_workers(5, seed=31)
    jobs = generate_workloads(6, seed=31)
    options = catalog(workers, jobs, 15)
    for optimize in (True, False):
        selected, statuses = rolling(workers, jobs, slot_seconds=15, optimize=optimize)
        assert selected
        assert statuses
        validate_plan(selected, options)
