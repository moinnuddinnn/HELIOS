"""Dashboard routes preserve coordinator authentication and task protocol."""

import json

import pytest
from fastapi.testclient import TestClient

from helios.agent.store import Queue
from helios.studio.app import create_app

TOKEN = "test-only-studio-operator-123456"


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(Queue(tmp_path / "test.db"), TOKEN, tmp_path))


def test_studio_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "HELIOS Studio" in response.text
    assert TOKEN not in response.text
    assert client.get("/studio/assets/app.js").status_code == 200


@pytest.mark.parametrize(
    "route", ["/network", "/studio/research", "/studio/ledger", "/studio/ledger/live"]
)
def test_requires_token(client, route):
    assert client.get(route).status_code == 401


def test_missing_reports(client):
    headers = {"X-Helios-Token": TOKEN}
    assert client.get("/studio/research", headers=headers).json()["dqn"] is None
    assert client.get("/studio/ledger", headers=headers).json()["report"] is None


def test_research_report(tmp_path):
    path = tmp_path / "experiments/results"
    path.mkdir(parents=True)
    report = {"data_origin": "SYNTHETIC_SIMULATION", "summary": []}
    (path / "dqn_evaluation.json").write_text(json.dumps(report))
    client = TestClient(create_app(Queue(tmp_path / "test.db"), TOKEN, tmp_path))
    response = client.get("/studio/research", headers={"X-Helios-Token": TOKEN})
    assert response.json()["dqn"] == report


def test_original_task_api(client):
    headers = {"X-Helios-Token": TOKEN}
    response = client.post(
        "/tasks",
        headers=headers,
        json={"kind": "matrix_multiply", "size": 32, "iterations": 2},
    )
    assert response.status_code == 201
    tasks = client.get("/network", headers=headers).json()["tasks"]
    assert tasks[0]["id"] == response.json()["task_id"]
    assert tasks[0]["state"] == "queued"


def test_live_failure(client, monkeypatch):
    def offline(_path):
        raise RuntimeError("offline")

    monkeypatch.setattr("helios.studio.app.live_ledger", offline)
    response = client.get("/studio/ledger/live", headers={"X-Helios-Token": TOKEN})
    assert response.status_code == 503


def test_live_readback(client, monkeypatch):
    expected = {"chain_id": 31337, "total_on_chain": 1, "records": []}
    monkeypatch.setattr("helios.studio.app.live_ledger", lambda _path: expected)
    response = client.get("/studio/ledger/live", headers={"X-Helios-Token": TOKEN})
    assert response.status_code == 200
    assert response.json() == expected
