import pytest

from helios.benchmark.workloads import prepare_workload


def test_matrix_execution():
    execute = prepare_workload("matrix_multiply", 32, 2)

    result = execute()

    assert result["checksum"] > 0


def test_matrix_reproducibility():
    first = prepare_workload("matrix_multiply", 32, 2, seed=42)()

    second = prepare_workload("matrix_multiply", 32, 2, seed=42)()

    assert first["checksum"] == pytest.approx(second["checksum"])


def test_neural_network_execution():
    execute = prepare_workload("train_mlp", 16, 2)

    result = execute()

    assert 0 <= result["accuracy"] <= 1


def test_random_forest_execution():
    execute = prepare_workload("train_random_forest", 5, 1)

    result = execute()

    assert 0 <= result["accuracy"] <= 1


def test_invalid_workload():
    with pytest.raises(ValueError):
        prepare_workload("unknown", 10, 1)


def test_invalid_workload_size():
    with pytest.raises(ValueError):
        prepare_workload("matrix_multiply", 0, 1)


def test_excessive_matrix_size():
    with pytest.raises(ValueError):
        prepare_workload("matrix_multiply", 10000, 1)
