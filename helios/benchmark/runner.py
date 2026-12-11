"""Execute computational benchmarks and collect telemetry."""

from time import perf_counter, process_time

import psutil
from threadpoolctl import threadpool_limits

from helios.benchmark.hardware import discover_hardware
from helios.benchmark.telemetry import (
    EnergyReading,
    counter_delta_joules,
    discover_rapl,
    estimate_energy,
)
from helios.benchmark.workloads import prepare_workload


def run_benchmark(
    kind: str,
    size: int,
    iterations: int,
    threads: int = 1,
    seed: int = 42,
    assumed_power_watts: float | None = None,
    worker_id: str = "LOCAL-001",
) -> dict:
    """Execute a benchmark and return a structured observation."""

    hardware = discover_hardware()
    process = psutil.Process()

    execute = prepare_workload(
        kind,
        size,
        iterations,
        threads,
        seed,
    )

    counter = discover_rapl()
    initial_energy = None

    cpu_load = psutil.cpu_percent(interval=0.1)

    memory_before = process.memory_info().rss / 1024**2

    with threadpool_limits(limits=threads):
        if counter is not None:
            try:
                initial_energy = counter.read()
            except (OSError, ValueError):
                counter = None

        start_wall = perf_counter()
        start_cpu = process_time()

        result = execute()

        cpu_seconds = process_time() - start_cpu
        runtime = perf_counter() - start_wall

        reading = estimate_energy(
            runtime,
            assumed_power_watts,
        )

        if counter is not None and initial_energy is not None:
            try:
                final_energy = counter.read()

                joules = counter_delta_joules(
                    initial_energy,
                    final_energy,
                    counter.maximum_uj,
                )

                if joules > 0:
                    reading = EnergyReading(
                        joules=joules,
                        method="INTEL_RAPL_PACKAGE",
                        scope="single_cpu_package",
                    )

            except (OSError, ValueError):
                pass

    memory_after = process.memory_info().rss / 1024**2

    joules = reading.joules

    return {
        "worker_id": worker_id,
        "data_origin": "LOCAL_BENCHMARK",
        "runtime_origin": "MEASURED_WALL_CLOCK",
        "workload_type": kind,
        "size": size,
        "iterations": iterations,
        "threads": threads,
        "seed": seed,
        **hardware.to_dict(),
        "cpu_load_before_percent": cpu_load,
        "runtime_seconds": runtime,
        "cpu_seconds": cpu_seconds,
        "rss_before_mb": memory_before,
        "rss_after_mb": memory_after,
        "energy_joules": joules,
        "energy_wh": (joules / 3600 if joules is not None else None),
        "energy_kwh": (joules / 3_600_000 if joules is not None else None),
        "energy_method": reading.method,
        "energy_scope": reading.scope,
        "assumed_power_watts": (
            assumed_power_watts
            if reading.method == "ESTIMATED_CONSTANT_POWER"
            else None
        ),
        **result,
    }
