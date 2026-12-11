"""Conventional and multi-objective scheduling policies."""

import random
from enum import Enum

from helios.core.worker import Worker
from helios.core.workload import Workload
from helios.scheduler.constraints import eligible_workers
from helios.simulator.estimator import (
    ExecutionEstimate,
    estimate_execution,
)


class Policy(str, Enum):
    """Supported computational scheduling strategies."""

    RANDOM = "random"
    ROUND_ROBIN = "round_robin"
    FASTEST = "fastest"
    MIN_ENERGY = "min_energy"
    MIN_CARBON = "min_carbon"
    BALANCED = "balanced"


class Scheduler:
    """Select deadline-feasible computational assignments."""

    def __init__(
        self,
        policy: Policy = Policy.BALANCED,
        seed: int = 42,
    ):
        self.policy = Policy(policy)
        self.rng = random.Random(seed)
        self.last_worker_id = ""

    def select(
        self,
        workers: list[Worker],
        workload: Workload,
        now: float,
    ) -> ExecutionEstimate | None:
        """Select the most appropriate available worker."""

        candidates = eligible_workers(workers, workload)

        estimates = [estimate_execution(worker, workload, now) for worker in candidates]

        estimates = sorted(
            (estimate for estimate in estimates if estimate.meets_deadline),
            key=lambda estimate: estimate.worker_id,
        )

        if not estimates:
            return None

        if self.policy == Policy.RANDOM:
            return self.rng.choice(estimates)

        if self.policy == Policy.ROUND_ROBIN:
            selected = next(
                (
                    estimate
                    for estimate in estimates
                    if estimate.worker_id > self.last_worker_id
                ),
                estimates[0],
            )

            self.last_worker_id = selected.worker_id
            return selected

        if self.policy == Policy.FASTEST:
            return min(
                estimates,
                key=lambda item: item.runtime_seconds,
            )

        if self.policy == Policy.MIN_ENERGY:
            return min(
                estimates,
                key=lambda item: item.energy_kwh,
            )

        if self.policy == Policy.MIN_CARBON:
            return min(
                estimates,
                key=lambda item: item.emissions_grams,
            )

        return self._balanced(estimates, candidates)

    def _balanced(
        self,
        estimates: list[ExecutionEstimate],
        workers: list[Worker],
    ) -> ExecutionEstimate:
        """Apply normalized multi-objective optimization."""

        worker_map = {worker.worker_id: worker for worker in workers}

        max_time = max(item.runtime_seconds for item in estimates) or 1.0

        max_energy = max(item.energy_kwh for item in estimates) or 1.0

        max_carbon = max(item.emissions_grams for item in estimates) or 1.0

        def objective(item: ExecutionEstimate) -> float:
            time_score = item.runtime_seconds / max_time
            energy_score = item.energy_kwh / max_energy
            carbon_score = item.emissions_grams / max_carbon

            risk = 1.0 - worker_map[item.worker_id].reliability

            return (
                0.25 * time_score
                + 0.25 * energy_score
                + 0.40 * carbon_score
                + 0.10 * risk
            )

        return min(estimates, key=objective)
