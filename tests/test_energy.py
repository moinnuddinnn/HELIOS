import pytest

from helios.core.energy import (
    carbon_emissions,
    electricity_cost,
    energy_joules,
    energy_kwh,
    energy_wh,
    percentage_savings,
)


def test_energy_joules():
    assert energy_joules(100, 60) == 6000


def test_energy_wh():
    assert energy_wh(300, 1800) == 150


def test_energy_kwh():
    assert energy_kwh(1000, 3600) == 1


def test_carbon_emissions():
    assert carbon_emissions(10, 900) == 9000


def test_electricity_cost():
    assert electricity_cost(10, 7) == 70


def test_percentage_savings():
    assert percentage_savings(100, 80) == 20


def test_zero_energy():
    assert energy_joules(0, 3600) == 0


def test_negative_power():
    with pytest.raises(ValueError):
        energy_joules(-100, 60)


def test_negative_duration():
    with pytest.raises(ValueError):
        energy_joules(100, -60)


def test_zero_baseline():
    with pytest.raises(ValueError):
        percentage_savings(0, 10)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_power(value):
    with pytest.raises(ValueError):
        energy_joules(value, 60)


def test_negative_carbon_intensity():
    with pytest.raises(ValueError):
        carbon_emissions(10, -100)


def test_energy_efficiency_comparison():
    computer_a = energy_wh(300, 1800)
    computer_b = energy_wh(100, 3600)
    computer_c = energy_wh(500, 600)

    assert computer_c < computer_b < computer_a
