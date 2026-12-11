from helios.benchmark.hardware import (
    cpu_model,
    discover_hardware,
)


def test_cpu_model():
    assert cpu_model()


def test_cpu_discovery():
    hardware = discover_hardware()

    assert hardware.logical_cores > 0
    assert hardware.physical_cores > 0


def test_memory_discovery():
    hardware = discover_hardware()

    assert hardware.total_ram_mb > 0
    assert hardware.available_ram_mb >= 0
    assert hardware.available_ram_mb <= hardware.total_ram_mb


def test_serialization():
    data = discover_hardware().to_dict()

    assert "cpu_model" in data
    assert "logical_cores" in data
    assert "total_ram_mb" in data
