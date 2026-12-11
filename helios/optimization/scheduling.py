"""Adapters for HELIOS workloads and causal rolling-horizon scheduling."""

from collections import Counter
from math import ceil, floor, isfinite

from helios.optimization.model import BALANCED, Option, greedy, solve, validate_plan
from helios.scheduler.constraints import is_eligible
from helios.simulator.estimator import estimate_execution


def catalog(workers, jobs, slot_seconds=10, *, now=0, busy_until=None, lookahead=None):
    """Generate feasible choices; round reserved duration up, not actual runtime."""
    if not isfinite(slot_seconds) or slot_seconds <= 0 or now < 0:
        raise ValueError("Invalid time grid")
    if lookahead is not None and lookahead < 0:
        raise ValueError("Invalid lookahead")
    busy_until = busy_until or {}
    options = []
    for job in jobs:
        release = max(now, ceil(job.arrival_seconds / slot_seconds))
        for worker in workers:
            if not is_eligible(worker, job):
                continue
            first = max(release, busy_until.get(worker.worker_id, 0))
            last = floor(job.deadline_seconds / slot_seconds)
            if lookahead is not None:
                last = min(last, now + lookahead)
            for start in range(first, last + 1):
                estimate = estimate_execution(worker, job, start * slot_seconds)
                if not estimate.meets_deadline:
                    break
                end = start + max(1, ceil(estimate.runtime_seconds / slot_seconds))
                options.append(
                    Option(
                        job.workload_id,
                        worker.worker_id,
                        start,
                        end,
                        estimate.energy_kwh,
                        estimate.emissions_grams,
                        estimate.completion_seconds - job.arrival_seconds,
                        1 - worker.reliability,
                    )
                )
                if len(options) > 150_000:
                    raise ValueError(
                        "Catalog too large; increase slot size or reduce jobs"
                    )
    return tuple(options)


def rolling(
    workers,
    jobs,
    *,
    slot_seconds=10,
    horizon_slots=6,
    pending_limit=12,
    time_limit=0.25,
    weights=BALANCED,
    optimize=True,
):
    """Only see released jobs; commit just the current-slot assignments.

    Deterministic execution, no failures or retries; future plans are tentative.
    """
    if not jobs or pending_limit < 1 or horizon_slots < 0 or slot_seconds <= 0:
        raise ValueError("Invalid rolling experiment")
    remaining = {job.workload_id: job for job in jobs}
    if len(remaining) != len(jobs):
        raise ValueError("Duplicate job IDs")
    busy_until = {}
    selected = []
    statuses = Counter()
    start_slot = min(ceil(job.arrival_seconds / slot_seconds) for job in jobs)
    end_slot = max(floor(job.deadline_seconds / slot_seconds) for job in jobs)
    for now in range(start_slot, end_slot + 1):
        if not remaining:
            break
        timestamp = now * slot_seconds
        remaining = {
            key: job
            for key, job in remaining.items()
            if job.deadline_seconds > timestamp
        }
        if not any(
            worker.is_available and busy_until.get(worker.worker_id, 0) <= now
            for worker in workers
        ):
            continue
        pending = sorted(
            (job for job in remaining.values() if job.arrival_seconds <= timestamp),
            key=lambda job: (job.deadline_seconds, job.workload_id),
        )[:pending_limit]
        if not pending:
            continue
        options = catalog(
            workers,
            pending,
            slot_seconds,
            now=now,
            busy_until=busy_until,
            lookahead=horizon_slots if optimize else 0,
        )
        if not any(option.start == now for option in options):
            continue
        if optimize:
            plan = solve(options, weights, time_limit)
        else:
            plan = greedy(options, weights, [job.workload_id for job in pending])
        statuses[plan.status] += 1
        for option in plan.selected:
            if option.start == now:
                selected.append(option)
                busy_until[option.worker] = option.end
                remaining.pop(option.job)
    # Verify against the full offline feasibility catalog (post-hoc only).
    validate_plan(selected, catalog(workers, jobs, slot_seconds))
    return tuple(selected), dict(statuses)
