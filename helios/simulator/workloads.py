"""Synthetic computational workload generation."""

import random

from helios.core.workload import (
    Accelerator,
    Workload,
    WorkloadType,
)


def generate_workloads(
    count: int = 100,
    seed: int = 42,
) -> list[Workload]:
    """Generate reproducible workloads with variable arrival times."""

    if count <= 0:
        raise ValueError("Workload count must be positive")

    rng = random.Random(seed)
    workloads = []
    arrival = 0.0

    categories = tuple(WorkloadType)

    for index in range(count):
        arrival += rng.expovariate(1 / 20)

        category = rng.choice(categories)

        gpu_required = (
            category
            in {
                WorkloadType.NEURAL_NETWORK_TRAINING,
                WorkloadType.IMAGE_INFERENCE,
            }
            and rng.random() < 0.4
        )

        accelerator = Accelerator.GPU if gpu_required else Accelerator.CPU

        gpu_memory = rng.choice([2048, 4096, 8192]) if gpu_required else 0

        workload = Workload(
            workload_id=f"JOB-{index + 1:05d}",
            name=category.value.replace("_", " ").title(),
            workload_type=category,
            work_units=round(rng.uniform(1000, 30000), 3),
            required_cpu_cores=rng.choice([1, 2, 4, 8]),
            required_ram_mb=rng.choice([1024, 2048, 4096, 8192]),
            accelerator=accelerator,
            required_gpu_memory_mb=gpu_memory,
            arrival_seconds=arrival,
            deadline_seconds=arrival + rng.uniform(60, 900),
        )

        workloads.append(workload)

    return workloads
