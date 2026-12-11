import pytest

from helios.simulator.engine import decision_stream
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def test_interactive_assignment():
    stream = decision_stream(
        generate_workers(count=30),
        generate_workloads(count=1),
    )

    decision = next(stream)
    worker_id = decision.candidates[0].worker_id

    with pytest.raises(StopIteration) as finished:
        stream.send(worker_id)

    result = finished.value.value

    assert result.metrics()["completed"] == 1


def test_deferred_assignment_expires():
    stream = decision_stream(
        generate_workers(count=30),
        generate_workloads(count=1),
    )

    next(stream)

    with pytest.raises(StopIteration) as finished:
        stream.send(None)

    result = finished.value.value

    assert result.metrics()["expired"] == 1
    assert result.metrics()["energy_kwh"] == 0


def test_invalid_interactive_assignment():
    stream = decision_stream(
        generate_workers(count=30),
        generate_workloads(count=1),
    )

    next(stream)

    with pytest.raises(ValueError, match="Invalid scheduling action"):
        stream.send("UNKNOWN-WORKER")
