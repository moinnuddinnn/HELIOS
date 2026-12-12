"""Read-only authenticated access to the committed research reports."""

import csv
import json
from pathlib import Path

from fastapi import Header

REPORTS = {
    "benchmark": "benchmark_v2.json",
    "prediction": "prediction_v2.json",
    "rl": "dqn_v2_evaluation.json",
    "optimization": "optimization_v2.json",
    "trace": "trace_replay.json",
}


def read_reports(root):
    """Only read fixed filenames; distinguish absent and malformed reports."""
    root = Path(root)
    directory = root / "experiments/results"
    reports = {}
    errors = {}
    for key, name in REPORTS.items():
        try:
            value = json.loads((directory / name).read_text())
            if not isinstance(value, dict):
                raise TypeError("Expected an object")
            reports[key] = value
        except (OSError, ValueError, TypeError):
            reports[key] = None
            errors[key] = f"Missing or invalid {name}"
    try:
        with (directory / "thread_scaling_v2.csv").open(newline="") as file:
            reports["scaling"] = list(csv.DictReader(file))
    except (OSError, csv.Error):
        reports["scaling"] = None
        errors["scaling"] = "Missing or invalid thread_scaling_v2.csv"
    return {"reports": reports, "errors": errors}


def install_research(app, authorize, root):
    """Reuse Studio's operator authorization, never expose arbitrary files."""

    @app.get("/studio/research/v2")
    def research_v2(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        return read_reports(root)
