"""Calibrated, CPU-only benchmark measurements for HELIOS v2."""

import math
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np
import psutil
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from helios.benchmark.telemetry import counter_delta_joules, discover_rapl
from helios.benchmark.workloads import prepare_workload


@dataclass(frozen=True)
class Config:
    workload_type: str
    size: int
    iterations: int
    threads: int

    @property
    def config_id(self) -> str:
        return f"{self.workload_type}:{self.size}:{self.iterations}:{self.threads}"


def configurations(threads=(1, 2, 4)):
    """48 workload configurations per thread setting."""
    grids = {
        "matrix_multiply": ((128, 256, 512, 768), (1, 4)),
        "train_mlp": ((16, 32, 64, 96), (2, 5)),
        "train_random_forest": ((8, 12, 16, 24, 32, 40, 48, 64), (1,)),
        "train_svm": ((200, 400, 800, 1200), (1, 2)),
        "fft": ((1024, 4096, 16384, 65536), (2, 8)),
        "convolution": ((32, 64, 128, 256), (1, 4)),
    }
    return [
        Config(kind, size, iterations, count)
        for kind, (sizes, steps) in grids.items()
        for size in sizes
        for iterations in steps
        for count in threads
    ]


def prepare(config, seed=42):
    """Return a repeatable callable; model fits start from scratch."""
    kind, size, iterations, threads = (
        config.workload_type,
        config.size,
        config.iterations,
        config.threads,
    )
    if kind in {"matrix_multiply", "train_mlp", "train_random_forest"}:
        return prepare_workload(kind, size, iterations, threads, seed)
    if config not in configurations((threads,)):
        raise ValueError("Unsupported v2 workload configuration")
    rng = np.random.default_rng(seed)
    if kind == "train_svm":
        x, y = load_digits(return_X_y=True)
        x_train, x_test, y_train, y_test = train_test_split(
            x / 16.0, y, test_size=0.2, random_state=seed, stratify=y
        )

        def run_svm():
            for _ in range(iterations):
                model = SVC(kernel="rbf", gamma="scale")
                model.fit(x_train[:size], y_train[:size])
                accuracy = model.score(x_test, y_test)
            return {"checksum": None, "accuracy": float(accuracy)}

        return run_svm
    if kind == "fft":
        signal = rng.standard_normal(size)

        def run_fft():
            for _ in range(iterations):
                output = np.fft.rfft(signal)
            return {"checksum": float(np.abs(output).sum()), "accuracy": None}

        return run_fft
    pixels = rng.random((size, size))
    kernel = rng.random((3, 3))
    windows = np.lib.stride_tricks.sliding_window_view(pixels, (3, 3))

    def run_convolution():
        for _ in range(iterations):
            output = np.einsum("ijkl,kl->ij", windows, kernel, optimize=False)
        return {"checksum": float(output.sum()), "accuracy": None}

    return run_convolution


def complexity(config):
    """Approximate algorithmic features, not measured FLOPs."""
    size, steps = config.size, config.iterations
    kind = config.workload_type
    proxy = {
        "matrix_multiply": 2 * size**3 * steps,
        "train_mlp": 1437 * (64 * size + size * 10) * steps,
        "train_random_forest": size * 1437 * math.log2(1437),
        "train_svm": size**2 * 64 * steps,
        "fft": size * math.log2(size) * steps,
        "convolution": 9 * (size - 2) ** 2 * steps,
    }[kind]
    return float(proxy)


def calibrate(execute, target_seconds=0.15, max_batch=128):
    """Warm up and select a bounded batch count, outside observations."""
    if target_seconds <= 0 or max_batch < 1:
        raise ValueError("Invalid calibration parameters")
    execute()
    start = time.perf_counter()
    execute()
    elapsed = max(time.perf_counter() - start, 1e-9)
    return max(1, min(max_batch, math.ceil(target_seconds / elapsed)))


def temperature():
    """Highest readable CPU sensor value, or None."""
    if not hasattr(psutil, "sensors_temperatures"):
        return None
    try:
        sensors = psutil.sensors_temperatures()
    except (OSError, RuntimeError):
        return None
    values = [
        sensor.current
        for name, readings in sensors.items()
        if name in {"coretemp", "k10temp", "cpu_thermal", "zenpower"}
        for sensor in readings
        if math.isfinite(sensor.current)
    ]
    return max(values, default=None)


def measure(execute, config, batch_count, sample_interval=0.01):
    """Measure a repeated batch, with process RSS and package energy scope."""
    if batch_count < 1 or sample_interval <= 0:
        raise ValueError("Invalid measurement configuration")
    process = psutil.Process()
    rss_before = process.memory_info().rss
    samples = [rss_before]
    stop = threading.Event()

    def sample():
        while not stop.wait(sample_interval):
            samples.append(process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    temp_before = temperature()
    load_before = psutil.cpu_percent(interval=None)
    counter = discover_rapl()
    energy_start = None
    energy = None
    with threadpool_limits(limits=config.threads):
        monitor.start()
        try:
            if counter is not None:
                try:
                    energy_start = counter.read()
                except (OSError, ValueError):
                    counter = None
            cpu_start = time.process_time()
            start = time.perf_counter()
            for _ in range(batch_count):
                result = execute()
            elapsed = time.perf_counter() - start
            cpu_elapsed = time.process_time() - cpu_start
            if counter is not None and energy_start is not None:
                try:
                    energy = counter_delta_joules(
                        energy_start, counter.read(), counter.maximum_uj
                    )
                except (OSError, ValueError):
                    energy = None
        finally:
            stop.set()
            monitor.join()
    rss_after = process.memory_info().rss
    samples.append(rss_after)
    return {
        **asdict(config),
        "config_id": config.config_id,
        "complexity_proxy": complexity(config),
        "batch_count": batch_count,
        "batch_runtime_seconds": elapsed,
        "runtime_seconds": elapsed / batch_count,
        "cpu_seconds": cpu_elapsed / batch_count,
        "cpu_core_equivalents": cpu_elapsed / max(elapsed, 1e-9),
        "cpu_load_before_percent": load_before,
        "rss_before_mb": rss_before / 1024**2,
        "rss_after_mb": rss_after / 1024**2,
        "sampled_peak_rss_mb": max(samples) / 1024**2,
        "rss_sample_count": len(samples),
        "temperature_before_c": temp_before,
        "temperature_after_c": temperature(),
        "batch_energy_joules": energy,
        "energy_joules": None if energy is None else energy / batch_count,
        "energy_method": "UNAVAILABLE" if energy is None else "INTEL_RAPL_PACKAGE",
        "energy_scope": "unknown" if energy is None else "single_cpu_package",
        "runtime_origin": "MEASURED_BATCH_WALL_CLOCK_PER_INVOCATION",
        "data_origin": "LOCAL_BENCHMARK_V2",
        **result,
    }
