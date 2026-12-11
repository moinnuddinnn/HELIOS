"""Physical hardware discovery for HELIOS."""

import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


@dataclass(frozen=True)
class HardwareInfo:
    """Physical computational hardware information."""

    cpu_model: str
    architecture: str
    operating_system: str
    physical_cores: int
    logical_cores: int
    total_ram_mb: float
    available_ram_mb: float
    cpu_frequency_mhz: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def cpu_model() -> str:
    """Retrieve the CPU model on Linux."""

    path = Path("/proc/cpuinfo")

    try:
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")

            if key.strip() == "model name":
                return value.strip()
    except OSError:
        pass

    return platform.processor() or platform.machine()


def discover_hardware() -> HardwareInfo:
    """Discover the current computer's hardware."""

    memory = psutil.virtual_memory()
    frequency = psutil.cpu_freq()

    return HardwareInfo(
        cpu_model=cpu_model(),
        architecture=platform.machine(),
        operating_system=platform.system(),
        physical_cores=psutil.cpu_count(logical=False) or 1,
        logical_cores=psutil.cpu_count(logical=True) or 1,
        total_ram_mb=round(memory.total / 1024**2, 2),
        available_ram_mb=round(memory.available / 1024**2, 2),
        cpu_frequency_mhz=(frequency.current if frequency else None),
    )
