import pytest

from helios.simulator.carbon import carbon_intensity
from helios.simulator.workers import REGIONS


def test_positive_carbon_intensity():
    assert carbon_intensity("Hyderabad", 0) > 0


def test_daily_periodicity():
    first = carbon_intensity("Hyderabad", 0)
    second = carbon_intensity("Hyderabad", 86400)

    assert first == pytest.approx(second)


def test_time_variation():
    morning = carbon_intensity("Hyderabad", 7 * 3600)
    evening = carbon_intensity("Hyderabad", 19 * 3600)

    assert morning < evening


def test_carbon_bounds():
    baseline = REGIONS["Hyderabad"]

    for hour in range(24):
        value = carbon_intensity(
            "Hyderabad",
            hour * 3600,
        )

        assert baseline * 0.75 <= value <= baseline * 1.25


def test_invalid_region():
    with pytest.raises(ValueError):
        carbon_intensity("Unknown", 0)


def test_invalid_time():
    with pytest.raises(ValueError):
        carbon_intensity("Hyderabad", -1)
