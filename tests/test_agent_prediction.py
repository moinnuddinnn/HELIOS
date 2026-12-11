"""Test the coordinator scheduling integration without model artifacts."""

from helios.agent.store import Queue


def test_predictor_selects_best_worker(tmp_path):
    queue = Queue(
        tmp_path / "test.db",
        predictor=lambda profile, spec: {
            "A": 2.0,
            "B": 1.0,
        }[profile["worker_id"]],
    )
    for worker in ("A", "B"):
        queue.register(
            {"worker_id": worker, "logical_cores": 4, "available_ram_mb": 4096}
        )
    queue.submit({"threads": 1, "deadline_seconds": 120, "mode": "fastest"})
    assert queue.claim("A") is None
    assert queue.claim("B")["selection"] == "ml_fastest"


def test_unknown_hardware_uses_explicit_fallback(tmp_path):
    queue = Queue(tmp_path / "test.db", predictor=lambda profile, spec: None)
    queue.register({"worker_id": "A", "logical_cores": 4, "available_ram_mb": 4096})
    queue.submit({"threads": 1, "deadline_seconds": 120, "mode": "energy"})
    assert queue.claim("A")["selection"] == "fair_available_fallback"
