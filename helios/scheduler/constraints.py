"""Hardware eligibility constraints for computational scheduling."""

from helios.core.worker import Worker
from helios.core.workload import Accelerator, Workload


def rejection_reasons(
    worker: Worker,
    workload: Workload,
) -> list[str]:
    """Return all reasons a worker cannot execute a workload."""

    reasons = []

    if not worker.is_available:
        reasons.append("Worker is unavailable")

    if worker.cpu_cores < workload.required_cpu_cores:
        reasons.append("Insufficient CPU cores")

    if worker.available_ram_mb < workload.required_ram_mb:
        reasons.append("Insufficient RAM")

    if workload.accelerator == Accelerator.GPU:

        if not worker.has_gpu:
            reasons.append("GPU unavailable")

        elif (
            worker.available_gpu_memory_mb
            < workload.required_gpu_memory_mb
        ):
            reasons.append("Insufficient GPU memory")

    return reasons


def is_eligible(
    worker: Worker,
    workload: Workload,
) -> bool:
    """Determine whether the worker satisfies resource constraints."""

    return not rejection_reasons(worker, workload)


def eligible_workers(
    workers: list[Worker],
    workload: Workload,
) -> list[Worker]:
    """Return all workers capable of executing the workload."""

    return [
        worker
        for worker in workers
        if is_eligible(worker, workload)
    ]
