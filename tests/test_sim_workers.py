import pytest

from helios.simulator.workers import REGIONS, generate_workers


def test_worker_count():
    assert len(generate_workers()) == 30


def test_unique_worker_ids():
    workers = generate_workers()

    assert len({w.worker_id for w in workers}) == 30


def test_reproducibility():
    assert generate_workers(seed=42) == generate_workers(seed=42)


def test_different_seeds():
    assert generate_workers(seed=42) != generate_workers(seed=43)


def test_gpu_workers():
    workers = generate_workers()

    assert sum(w.has_gpu for w in workers) == 12


def test_valid_regions():
    workers = generate_workers()

    assert all(w.region in REGIONS for w in workers)


def test_positive_power():
    assert all(w.estimated_power_watts > 0 for w in generate_workers())


def test_invalid_count():
    with pytest.raises(ValueError):
        generate_workers(count=0)
