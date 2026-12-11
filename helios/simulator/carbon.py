"""Synthetic time-varying electricity carbon profiles."""

import math

from helios.simulator.workers import REGIONS

SECONDS_PER_DAY = 86400
AMPLITUDE = 0.25
PEAK_SECONDS = 19 * 3600


def carbon_intensity(
    region: str,
    time_seconds: float,
) -> float:
    """Return simulated electricity intensity in gCO2/kWh."""

    if region not in REGIONS:
        raise ValueError(f"Unknown region: {region}")

    if not math.isfinite(time_seconds) or time_seconds < 0:
        raise ValueError("Time must be finite and non-negative")

    phase = 2 * math.pi * (time_seconds - PEAK_SECONDS) / SECONDS_PER_DAY

    multiplier = 1 + AMPLITUDE * math.cos(phase)

    return REGIONS[region] * multiplier
