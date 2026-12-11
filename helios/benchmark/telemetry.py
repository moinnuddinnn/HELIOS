"""Hardware energy measurement and explicit estimation."""

import math
from dataclasses import dataclass
from pathlib import Path

from helios.core.energy import energy_joules


@dataclass(frozen=True)
class EnergyReading:
    """Energy observation with measurement provenance."""

    joules: float | None
    method: str
    scope: str


@dataclass(frozen=True)
class RaplCounter:
    """Linux Intel RAPL package energy counter."""

    path: Path
    maximum_uj: int

    def read(self) -> int:
        return int((self.path / "energy_uj").read_text().strip())


def counter_delta_joules(
    start_uj: int,
    end_uj: int,
    maximum_uj: int,
) -> float:
    """Calculate energy, accounting for one counter rollover."""

    if maximum_uj <= 0:
        raise ValueError("Invalid counter range")

    if not 0 <= start_uj < maximum_uj:
        raise ValueError("Invalid starting energy reading")

    if not 0 <= end_uj < maximum_uj:
        raise ValueError("Invalid ending energy reading")

    delta = (end_uj - start_uj) % maximum_uj

    return delta / 1_000_000


def discover_rapl(
    root: Path = Path("/sys/class/powercap"),
) -> RaplCounter | None:
    """Find a readable Intel CPU-package energy counter."""

    candidates = sorted(
        set(root.glob("intel-rapl:*")) | set(root.glob("intel-rapl/intel-rapl:*"))
    )

    for path in candidates:
        try:
            name = (path / "name").read_text().strip()

            if not name.startswith("package-"):
                continue

            maximum = int((path / "max_energy_range_uj").read_text().strip())

            counter = RaplCounter(path, maximum)

            reading = counter.read()

            if maximum > 0 and 0 <= reading < maximum:
                return counter

        except (OSError, ValueError):
            continue

    return None


def estimate_energy(
    duration_seconds: float,
    assumed_power_watts: float | None,
) -> EnergyReading:
    """Estimate energy using an explicitly supplied power value."""

    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Invalid duration")

    if assumed_power_watts is None:
        return EnergyReading(
            joules=None,
            method="UNAVAILABLE",
            scope="unknown",
        )

    if not math.isfinite(assumed_power_watts) or assumed_power_watts <= 0:
        raise ValueError("Assumed power must be finite and positive")

    return EnergyReading(
        joules=energy_joules(
            assumed_power_watts,
            duration_seconds,
        ),
        method="ESTIMATED_CONSTANT_POWER",
        scope="assumed_computing_device",
    )
