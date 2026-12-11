import pytest

from helios.benchmark.telemetry import (
    counter_delta_joules,
    discover_rapl,
    estimate_energy,
)


def test_energy_counter_delta():
    assert (
        counter_delta_joules(
            1_000_000,
            3_000_000,
            10_000_000,
        )
        == 2
    )


def test_energy_counter_rollover():
    assert (
        counter_delta_joules(
            9_000_000,
            1_000_000,
            10_000_000,
        )
        == 2
    )


def test_invalid_counter_range():
    with pytest.raises(ValueError):
        counter_delta_joules(10, 20, 0)


def test_invalid_counter_reading():
    with pytest.raises(ValueError):
        counter_delta_joules(-1, 20, 100)


def test_estimated_energy():
    result = estimate_energy(10, 35)

    assert result.joules == 350
    assert result.method == "ESTIMATED_CONSTANT_POWER"


def test_unavailable_energy():
    result = estimate_energy(10, None)

    assert result.joules is None
    assert result.method == "UNAVAILABLE"


def test_invalid_assumed_power():
    with pytest.raises(ValueError):
        estimate_energy(10, -20)


def test_missing_rapl(tmp_path):
    assert discover_rapl(tmp_path) is None


def test_rapl_discovery(tmp_path):
    path = tmp_path / "intel-rapl:0"
    path.mkdir()

    (path / "name").write_text("package-0")
    (path / "energy_uj").write_text("1000000")
    (path / "max_energy_range_uj").write_text("10000000")

    counter = discover_rapl(tmp_path)

    assert counter is not None
    assert counter.read() == 1_000_000
