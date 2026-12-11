"""Fundamental energy and carbon calculations for HELIOS."""

import math


def _validate_nonnegative(name: str, value: float) -> None:
    """Reject invalid physical quantities."""
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")


def energy_joules(power_watts: float, duration_seconds: float) -> float:
    """Calculate energy consumption in joules."""
    _validate_nonnegative("Power", power_watts)
    _validate_nonnegative("Duration", duration_seconds)

    return power_watts * duration_seconds


def energy_wh(power_watts: float, duration_seconds: float) -> float:
    """Calculate energy consumption in watt-hours."""
    return energy_joules(power_watts, duration_seconds) / 3600


def energy_kwh(power_watts: float, duration_seconds: float) -> float:
    """Calculate energy consumption in kilowatt-hours."""
    return energy_joules(power_watts, duration_seconds) / 3_600_000


def carbon_emissions(
    consumption_kwh: float,
    carbon_intensity: float,
) -> float:
    """Calculate estimated emissions in grams of CO2."""
    _validate_nonnegative("Energy consumption", consumption_kwh)
    _validate_nonnegative("Carbon intensity", carbon_intensity)

    return consumption_kwh * carbon_intensity


def electricity_cost(
    consumption_kwh: float,
    price_per_kwh: float,
) -> float:
    """Calculate electricity cost in the supplied currency."""
    _validate_nonnegative("Energy consumption", consumption_kwh)
    _validate_nonnegative("Electricity price", price_per_kwh)

    return consumption_kwh * price_per_kwh


def percentage_savings(baseline: float, optimized: float) -> float:
    """Calculate percentage savings relative to a baseline."""
    _validate_nonnegative("Baseline", baseline)
    _validate_nonnegative("Optimized value", optimized)

    if baseline == 0:
        raise ValueError("Baseline must be greater than zero")

    return ((baseline - optimized) / baseline) * 100
