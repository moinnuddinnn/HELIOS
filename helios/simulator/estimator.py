"""Analytical execution estimates for synthetic workloads."""

import math
from dataclasses import dataclass

from helios.core.energy import carbon_emissions, energy_kwh
from helios.core.worker import Worker
from helios.core.workload import Accelerator, Workload
from helios.scheduler.constraints import is_eligible
from helios.simulator.carbon import carbon_intensity


@dataclass(frozen=True)
class ExecutionEstimate:
    """Predicted consequences of a computational assignment."""

    worker_id: str
    workload_id: str
    runtime_seconds: float
    energy_kwh: float
    emissions_grams: float
    completion_seconds: float
    meets_deadline: bool


def estimate_execution(
    worker: Worker,
    workload: Workload,
    start_seconds: float | None = None,
) -> ExecutionEstimate:
    """Estimate workload execution on an eligible worker."""

    if not is_eligible(worker, workload):
        raise ValueError("Worker is not eligible for workload")

    if start_seconds is None:
        start_seconds = workload.arrival_seconds

    if not math.isfinite(start_seconds) or start_seconds < workload.arrival_seconds:
        raise ValueError("Invalid execution start time")

    speed = (
        worker.gpu_speed
        if workload.accelerator == Accelerator.GPU
        else worker.cpu_speed
    )

    runtime = workload.work_units / speed
    completion = start_seconds + runtime

    energy = energy_kwh(
        worker.estimated_power_watts,
        runtime,
    )

    midpoint = start_seconds + runtime / 2

    intensity = carbon_intensity(
        worker.region,
        midpoint,
    )

    emissions = carbon_emissions(energy, intensity)

    return ExecutionEstimate(
        worker_id=worker.worker_id,
        workload_id=workload.workload_id,
        runtime_seconds=runtime,
        energy_kwh=energy,
        emissions_grams=emissions,
        completion_seconds=completion,
        meets_deadline=(completion <= workload.deadline_seconds),
    )
