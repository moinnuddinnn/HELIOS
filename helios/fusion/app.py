"""Extend Studio with the v2 predictor and provenance-aware research views."""

import hmac
import os
from pathlib import Path

import joblib
from fastapi import Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from helios.agent.protocol import Spec
from helios.fusion.policy import FusionQueue, PredictionPolicy
from helios.studio.app import create_app as studio_app
from helios.studio.app import load_json

STATIC = Path(__file__).parent / "static"


def create_app(queue=None, admin_token=None, root=None):
    root = Path(root or Path.cwd())
    token = admin_token or os.environ.get("HELIOS_ADMIN_TOKEN")
    if queue is None:
        model = Path(
            os.environ.get(
                "HELIOS_PREDICTOR_V2", root / "experiments/models/predictor_v2.joblib"
            )
        )
        policy = PredictionPolicy(joblib.load(model))
        queue = FusionQueue(
            Path(os.environ.get("HELIOS_DB", root / "runtime/helios.sqlite3")), policy
        )
    app = studio_app(queue, token, root)
    app.mount("/fusion/assets", StaticFiles(directory=STATIC), name="fusion-assets")

    def authorize(candidate):
        if not hmac.compare_digest(candidate.encode(), token.encode()):
            raise HTTPException(401, "Invalid operator token")

    @app.get("/fusion", include_in_schema=False)
    def page():
        return FileResponse(
            STATIC / "index.html", headers={"Cache-Control": "no-store"}
        )

    @app.post("/fusion/preview")
    def preview(spec: Spec, x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        snapshot = queue.snapshot()
        busy = {
            task["worker_id"]
            for task in snapshot["tasks"]
            if task["state"] == "running"
        }
        rows = []
        for profile in snapshot["workers"]:
            eligible = (
                profile["online"]
                and profile["worker_id"] not in busy
                and profile["logical_cores"] >= spec.threads
                and profile["available_ram_mb"] >= 512
            )
            rows.append(
                {
                    "worker_id": profile["worker_id"],
                    "eligible_now": eligible,
                    **queue.policy.assess(profile, spec.model_dump()),
                }
            )
        candidates = [row for row in rows if row["eligible_now"]]
        comparable = bool(candidates) and all(
            row["supported"] and row["score"] is not None for row in candidates
        )
        return {
            "workers": rows,
            "all_candidates_comparable": comparable,
            "dispatch_policy": "v2_upper_if_comparable_else_fair",
            "scope": "Warmed benchmark invocation, not end-to-end latency; preview is not a reservation",
        }

    @app.get("/fusion/research")
    def research(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        result_dir = root / "experiments/results"
        files = {
            "benchmark": "benchmark_v2.json",
            "prediction": "prediction_v2.json",
            "rl": "dqn_v2_evaluation.json",
            "optimization": "optimization_v2.json",
            "trace": "trace_replay.json",
        }
        reports = {key: load_json(result_dir / name) for key, name in files.items()}
        # Training history and individual solver runs remain available in the source files.
        for key in ("rl", "optimization"):
            if reports[key] is not None:
                reports[key] = {
                    k: reports[key].get(k)
                    for k in ("data_origin", "configuration", "summary")
                }
        return reports

    @app.get("/fusion/status")
    def status(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        return {
            "model": queue.policy.bundle["selected_model"],
            "profile": queue.policy.bundle["profile"],
            "automatic_ledger": load_json(root / "runtime/fusion-anchor.json"),
            "rl_and_milp": "RESEARCH_ONLY",
        }

    return app
