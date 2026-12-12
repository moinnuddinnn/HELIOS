"""Test report access and the operator authentication boundary."""

import json

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from helios.studio.research_v2 import install_research, read_reports


def test_reports_preserve_training_and_solver_data(tmp_path):
    directory = tmp_path / "experiments/results"
    directory.mkdir(parents=True)
    report = {"training_history": [{"episode": 1, "reward": 2}]}
    (directory / "dqn_v2_evaluation.json").write_text(json.dumps(report))
    result = read_reports(tmp_path)
    assert result["reports"]["rl"] == report
    assert result["reports"]["prediction"] is None
    assert "prediction" in result["errors"]


def test_bad_report_does_not_block_other_reports(tmp_path):
    directory = tmp_path / "experiments/results"
    directory.mkdir(parents=True)
    (directory / "prediction_v2.json").write_text("not json")
    (directory / "thread_scaling_v2.csv").write_text(
        "workload_type,speedup_2\nfft,1.2\n"
    )
    result = read_reports(tmp_path)
    assert result["reports"]["prediction"] is None
    assert result["reports"]["scaling"] == [
        {"workload_type": "fft", "speedup_2": "1.2"}
    ]


def test_operator_token_required(tmp_path):
    app = FastAPI()

    def authorize(token):
        if token != "test-operator":
            raise HTTPException(401, "Invalid operator token")

    install_research(app, authorize, tmp_path)
    client = TestClient(app)
    assert client.get("/studio/research/v2").status_code == 401
    response = client.get(
        "/studio/research/v2", headers={"X-Helios-Token": "test-operator"}
    )
    assert response.status_code == 200
    assert "reports" in response.json()
