"""Reproducible heterogeneous worker generation."""

import random
from dataclasses import dataclass

from helios.core.worker import Worker


@dataclass(frozen=True)
class HardwareProfile:
    """Synthetic computational hardware configuration."""

    name: str
    cpu_cores: int
    ram_mb: int
    cpu_speed: float
    gpu_speed: float
    gpu_memory_mb: int
    power_watts: float
    reliability: float


PROFILES = (
    HardwareProfile(
        "Low-Power Computer",
        4,
        4096,
        40,
        0,
        0,
        15,
        0.96,
    ),
    HardwareProfile(
        "Consumer Laptop",
        8,
        8192,
        100,
        0,
        0,
        35,
        0.97,
    ),
    HardwareProfile(
        "Desktop Workstation",
        16,
        32768,
        300,
        0,
        0,
        120,
        0.98,
    ),
    HardwareProfile(
        "GPU Workstation",
        16,
        32768,
        350,
        1500,
        8192,
        250,
        0.98,
    ),
    HardwareProfile(
        "Computing Server",
        32,
        65536,
        700,
        2500,
        16384,
        350,
        0.99,
    ),
)

# Illustrative regional emission factors in gCO2/kWh.
# These are not actual measurements of Indian cities.
REGIONS = {
    "Hyderabad": 650.0,
    "Mumbai": 700.0,
    "Bengaluru": 450.0,
    "Chennai": 500.0,
    "Delhi": 750.0,
    "Ahmedabad": 550.0,
}


def generate_workers(
    count: int = 30,
    seed: int = 42,
) -> list[Worker]:
    """Generate a deterministic heterogeneous computing network."""

    if count <= 0:
        raise ValueError("Worker count must be positive")

    rng = random.Random(seed)
    regions = tuple(REGIONS)
    workers = []

    for index in range(count):
        profile = PROFILES[index % len(PROFILES)]
        region = rng.choice(regions)

        cpu_multiplier = rng.uniform(0.85, 1.15)
        power_multiplier = rng.uniform(0.90, 1.10)

        worker = Worker(
            worker_id=f"NODE-{index + 1:03d}",
            name=f"{profile.name} {index + 1}",
            region=region,
            cpu_cores=profile.cpu_cores,
            available_ram_mb=profile.ram_mb,
            cpu_speed=round(profile.cpu_speed * cpu_multiplier, 3),
            gpu_speed=round(profile.gpu_speed * cpu_multiplier, 3),
            available_gpu_memory_mb=profile.gpu_memory_mb,
            estimated_power_watts=round(profile.power_watts * power_multiplier, 3),
            carbon_intensity=REGIONS[region],
            reliability=profile.reliability,
        )

        workers.append(worker)

    return workers
