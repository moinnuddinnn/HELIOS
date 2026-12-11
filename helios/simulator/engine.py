"""Discrete-event simulation of computational workloads."""

import hashlib
import heapq
from collections.abc import Generator
from dataclasses import dataclass

from helios.core.worker import Worker
from helios.core.workload import Workload
from helios.scheduler.constraints import eligible_workers
from helios.scheduler.policies import Policy, Scheduler
from helios.simulator.estimator import ExecutionEstimate, estimate_execution

FINISH = 0
ARRIVAL = 1
DEADLINE = 2


@dataclass(frozen=True)
class Attempt:
    """One simulated execution attempt."""

    estimate: ExecutionEstimate
    attempt_number: int
    succeeded: bool


@dataclass(frozen=True)
class JobResult:
    """Final outcome of a computational workload."""

    workload_id: str
    status: str
    arrival_seconds: float
    finished_seconds: float
    deadline_seconds: float
    attempt_count: int


@dataclass(frozen=True)
class SimulationResult:
    """Complete experimental simulation output."""

    policy: str
    jobs: tuple[JobResult, ...]
    attempts: tuple[Attempt, ...]

    def metrics(self) -> dict:
        """Calculate comparable experimental metrics."""

        submitted = len(self.jobs)

        completed = [job for job in self.jobs if job.status == "completed"]

        on_time = sum(job.finished_seconds <= job.deadline_seconds for job in completed)

        energy = sum(attempt.estimate.energy_kwh for attempt in self.attempts)

        emissions = sum(attempt.estimate.emissions_grams for attempt in self.attempts)

        response_times = [
            job.finished_seconds - job.arrival_seconds for job in completed
        ]

        makespan = (
            max(job.finished_seconds for job in self.jobs)
            - min(job.arrival_seconds for job in self.jobs)
            if submitted
            else 0.0
        )

        return {
            "policy": self.policy,
            "data_origin": "SYNTHETIC_SIMULATION",
            "submitted": submitted,
            "completed": len(completed),
            "expired": sum(job.status == "expired" for job in self.jobs),
            "failed": sum(job.status == "failed" for job in self.jobs),
            "execution_attempts": len(self.attempts),
            "failed_attempts": sum(not attempt.succeeded for attempt in self.attempts),
            "completion_rate": (len(completed) / submitted if submitted else 0.0),
            "deadline_success_rate": (on_time / submitted if submitted else 0.0),
            "energy_kwh": energy,
            "emissions_grams": emissions,
            "makespan_seconds": makespan,
            "mean_response_seconds": (
                sum(response_times) / len(response_times) if response_times else 0.0
            ),
        }


@dataclass(frozen=True)
class Decision:
    """An interactive computational scheduling opportunity."""

    now: float
    workload: Workload
    available: tuple[Worker, ...]
    candidates: tuple[ExecutionEstimate, ...]
    queue_size: int
    busy_remaining: dict[str, float]
    attempts: tuple[Attempt, ...]
    finished: tuple[JobResult, ...]


def _execution_succeeds(
    seed: int,
    worker: Worker,
    workload_id: str,
    attempt_number: int,
) -> bool:
    """Generate a reproducible synthetic execution outcome."""

    key = f"{seed}:{worker.worker_id}:{workload_id}:{attempt_number}"

    digest = hashlib.sha256(key.encode()).digest()

    sample = int.from_bytes(digest[:8], "big") / 2**64

    return sample < worker.reliability


def decision_stream(
    workers: list[Worker],
    workloads: list[Workload],
    policy: Policy | str = Policy.BALANCED,
    seed: int = 42,
    simulate_failures: bool = False,
    max_attempts: int = 2,
) -> Generator[Decision, str | None, SimulationResult]:
    """Execute workloads using an event-driven virtual clock."""

    if max_attempts < 1:
        raise ValueError("At least one attempt is required")

    worker_map = {worker.worker_id: worker for worker in workers}

    jobs = {workload.workload_id: workload for workload in workloads}

    if len(worker_map) != len(workers):
        raise ValueError("Duplicate worker IDs")

    if len(jobs) != len(workloads):
        raise ValueError("Duplicate workload IDs")

    events = []
    pending = {}
    running = {}
    busy_workers = set()
    results = {}
    attempts = []

    attempt_counts = {workload_id: 0 for workload_id in jobs}

    def finalize(workload_id, status, now):
        job = jobs[workload_id]

        results[workload_id] = JobResult(
            workload_id=workload_id,
            status=status,
            arrival_seconds=job.arrival_seconds,
            finished_seconds=now,
            deadline_seconds=job.deadline_seconds,
            attempt_count=attempt_counts[workload_id],
        )

    for job in workloads:
        heapq.heappush(
            events,
            (job.arrival_seconds, ARRIVAL, job.workload_id),
        )

        heapq.heappush(
            events,
            (job.deadline_seconds, DEADLINE, job.workload_id),
        )

    while events and len(results) < len(jobs):
        now = events[0][0]

        # Process all events at the current simulated time.
        while events and events[0][0] == now:
            _, event_type, workload_id = heapq.heappop(events)

            if event_type == ARRIVAL:
                pending[workload_id] = jobs[workload_id]

            elif event_type == FINISH:
                estimate = running.pop(workload_id)
                busy_workers.remove(estimate.worker_id)

                worker = worker_map[estimate.worker_id]
                attempt_number = attempt_counts[workload_id]

                succeeded = not simulate_failures or _execution_succeeds(
                    seed,
                    worker,
                    workload_id,
                    attempt_number,
                )

                attempts.append(
                    Attempt(
                        estimate=estimate,
                        attempt_number=attempt_number,
                        succeeded=succeeded,
                    )
                )

                if succeeded:
                    finalize(workload_id, "completed", now)

                elif (
                    attempt_number < max_attempts
                    and now < jobs[workload_id].deadline_seconds
                ):
                    pending[workload_id] = jobs[workload_id]

                else:
                    finalize(workload_id, "failed", now)

            elif event_type == DEADLINE and workload_id in pending:
                pending.pop(workload_id)
                finalize(workload_id, "expired", now)

        # Assign queued jobs to currently unoccupied workers.
        for workload_id, job in list(pending.items()):
            available = [
                worker for worker in workers if worker.worker_id not in busy_workers
            ]

            candidates = tuple(
                estimate
                for worker in eligible_workers(available, job)
                if (estimate := estimate_execution(worker, job, now)).meets_deadline
            )

            if not candidates:
                continue

            decision = Decision(
                now=now,
                workload=job,
                available=tuple(available),
                candidates=candidates,
                queue_size=len(pending),
                busy_remaining={
                    item.worker_id: item.completion_seconds - now
                    for item in running.values()
                },
                attempts=tuple(attempts),
                finished=tuple(results.values()),
            )

            selected_id = yield decision

            if selected_id is None:
                continue

            estimate = next(
                (item for item in candidates if item.worker_id == selected_id),
                None,
            )

            if estimate is None:
                raise ValueError("Invalid scheduling action")

            if estimate is None:
                continue

            pending.pop(workload_id)

            busy_workers.add(estimate.worker_id)
            running[workload_id] = estimate

            attempt_counts[workload_id] += 1

            heapq.heappush(
                events,
                (
                    estimate.completion_seconds,
                    FINISH,
                    workload_id,
                ),
            )

    return SimulationResult(
        policy=policy.value if isinstance(policy, Policy) else policy,
        jobs=tuple(results[key] for key in sorted(results)),
        attempts=tuple(attempts),
    )


def run_simulation(
    workers: list[Worker],
    workloads: list[Workload],
    policy: Policy = Policy.BALANCED,
    seed: int = 42,
    simulate_failures: bool = False,
    max_attempts: int = 2,
) -> SimulationResult:
    """Run a conventional scheduling policy interactively."""

    scheduler = Scheduler(policy, seed=seed)

    stream = decision_stream(
        workers,
        workloads,
        policy=scheduler.policy,
        seed=seed,
        simulate_failures=simulate_failures,
        max_attempts=max_attempts,
    )

    try:
        decision = next(stream)

        while True:
            estimate = scheduler.select(
                list(decision.available),
                decision.workload,
                decision.now,
            )

            decision = stream.send(estimate.worker_id if estimate is not None else None)

    except StopIteration as finished:
        return finished.value
