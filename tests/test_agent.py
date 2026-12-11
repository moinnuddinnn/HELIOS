"""Coordinator protocol regression tests; no external service needed."""

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from helios.agent.api import create_app
from helios.agent.protocol import canonical, digest
from helios.agent.store import Queue

ADMIN = "test-only-admin-token-123456789"


@pytest.fixture
def network(tmp_path):
    now = [1000.0]
    path = tmp_path / "queue.db"
    queue = Queue(path, clock=lambda: now[0])
    client = TestClient(create_app(queue, ADMIN))
    return client, now, path


def register(client, worker_id):
    key = Ed25519PrivateKey.generate()
    response = client.post(
        "/workers/register",
        headers={"X-Helios-Token": ADMIN},
        json={
            "worker_id": worker_id,
            "public_key": key.public_key()
            .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
            .hex(),
            "cpu_model": "Test CPU",
            "logical_cores": 4,
            "total_ram_mb": 8192,
            "available_ram_mb": 4096,
        },
    )
    assert response.status_code == 201
    return key, {"X-Helios-Token": response.json()["token"]}


def submit(client, **overrides):
    response = client.post(
        "/tasks",
        headers={"X-Helios-Token": ADMIN},
        json={
            "kind": "matrix_multiply",
            "size": 32,
            "iterations": 2,
            **overrides,
        },
    )
    assert response.status_code == 201
    return response.json()["task_id"]


def claim(client, worker, headers):
    response = client.post(f"/workers/{worker}/claim", headers=headers)
    assert response.status_code == 200
    return response.json()["assignment"]


def signed(task, worker, key):
    spec = task["spec"]
    result = {
        "worker_id": worker,
        "workload_type": spec["kind"],
        **{k: spec[k] for k in ("size", "iterations", "threads", "seed")},
        "runtime_seconds": 0.1,
    }
    report = {
        "task_id": task["task_id"],
        "attempt_id": task["attempt_id"],
        "worker_id": worker,
        "spec_hash": digest(spec),
        "result": result,
        "result_hash": digest(result),
    }
    return {
        "attempt_id": task["attempt_id"],
        "report": report,
        "signature": key.sign(canonical(report)).hex(),
    }


def finish(client, worker, headers, task, body):
    return client.post(
        f"/workers/{worker}/tasks/{task['task_id']}/complete",
        headers=headers,
        json=body,
    )


def test_health_and_authorization(network):
    client, _, _ = network
    assert client.get("/health").status_code == 200
    assert client.get("/network").status_code == 401
    assert client.post("/workers/A/claim").status_code == 401


def test_reject_arbitrary_workload(network):
    client, _, _ = network
    response = client.post(
        "/tasks",
        headers={"X-Helios-Token": ADMIN},
        json={"kind": "shell", "size": 1, "iterations": 1},
    )
    assert response.status_code == 422


def test_signed_completion_and_replay(network):
    client, _, _ = network
    key, headers = register(client, "A")
    task_id = submit(client)
    task = claim(client, "A", headers)
    assert task["task_id"] == task_id
    body = signed(task, "A", key)
    assert finish(client, "A", headers, task, body).status_code == 200
    assert finish(client, "A", headers, task, body).status_code == 409


def test_tampered_report(network):
    client, _, _ = network
    key, headers = register(client, "A")
    submit(client)
    task = claim(client, "A", headers)
    body = signed(task, "A", key)
    body["report"]["result"]["runtime_seconds"] = 99
    body["report"]["result_hash"] = digest(body["report"]["result"])
    assert finish(client, "A", headers, task, body).status_code == 422


def test_expired_lease_reassigned_and_stale_result_rejected(network):
    client, now, _ = network
    key_a, headers_a = register(client, "A")
    _, headers_b = register(client, "B")
    submit(client)
    first = claim(client, "A", headers_a)
    now[0] += 21
    client.post(
        "/workers/B/heartbeat", headers=headers_b, json={"available_ram_mb": 4096}
    )
    second = claim(client, "B", headers_b)
    assert second["task_id"] == first["task_id"]
    assert second["attempt_id"] != first["attempt_id"]
    assert (
        finish(client, "A", headers_a, first, signed(first, "A", key_a)).status_code
        == 409
    )


def test_no_double_assignment_and_persistence(network):
    client, now, path = network
    _, headers = register(client, "A")
    submit(client)
    submit(client)
    assert claim(client, "A", headers) is not None
    assert claim(client, "A", headers) is None
    reopened = Queue(path, clock=lambda: now[0])
    assert sorted(t["state"] for t in reopened.snapshot()["tasks"]) == [
        "queued",
        "running",
    ]


def test_heartbeat_renews_lease(network):
    client, now, _ = network
    _, headers = register(client, "A")
    submit(client)
    task = claim(client, "A", headers)
    now[0] += 15
    response = client.post(
        "/workers/A/heartbeat",
        headers=headers,
        json={
            "available_ram_mb": 4096,
            "task_id": task["task_id"],
            "attempt_id": task["attempt_id"],
        },
    )
    assert response.json()["lease_valid"] is True
    now[0] += 10
    assert (
        client.get("/network", headers={"X-Helios-Token": ADMIN}).json()["tasks"][0][
            "state"
        ]
        == "running"
    )


def test_deadline_expiration(network):
    client, now, _ = network
    submit(client, deadline_seconds=10)
    now[0] += 11
    assert (
        client.get("/network", headers={"X-Helios-Token": ADMIN}).json()["tasks"][0][
            "state"
        ]
        == "expired"
    )
