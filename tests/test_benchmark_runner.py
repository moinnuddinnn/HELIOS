import pytest

from helios.benchmark.runner import run_benchmark


@pytest.fixture
def disable_rapl(monkeypatch):
    monkeypatch.setattr(
        "helios.benchmark.runner.discover_rapl",
        lambda: None,
    )


def test_benchmark_runtime(disable_rapl):
    result = run_benchmark("matrix_multiply", 32, 2)

    assert result["runtime_seconds"] > 0
    assert result["runtime_origin"] == "MEASURED_WALL_CLOCK"


def test_benchmark_memory(disable_rapl):
    result = run_benchmark("matrix_multiply", 32, 2)

    assert result["rss_before_mb"] > 0
    assert result["rss_after_mb"] > 0


def test_benchmark_energy_estimation(disable_rapl):
    result = run_benchmark(
        "matrix_multiply",
        32,
        2,
        assumed_power_watts=35,
    )

    assert result["energy_method"] == ("ESTIMATED_CONSTANT_POWER")

    assert result["energy_joules"] == pytest.approx(35 * result["runtime_seconds"])


def test_benchmark_unknown_energy(disable_rapl):
    result = run_benchmark("matrix_multiply", 32, 2)

    assert result["energy_joules"] is None
    assert result["energy_method"] == "UNAVAILABLE"
