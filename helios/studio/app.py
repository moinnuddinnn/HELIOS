"""Serve the dashboard alongside the original coordinator."""

import hmac
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from fastapi import Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from helios.agent.api import create_app as coordinator_app
from helios.landing.routes import install_landing
from helios.ledger.evidence import validate_task
from helios.studio.research_v2 import install_research

STATIC = Path(__file__).parent / "static"


def load_json(path):
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def live_ledger(db_path):
    """Read chain commitments; never send transactions from the browser."""
    from helios.ledger.cli import ARTIFACT, connect, load_contract, read_snapshot

    w3 = connect()
    contract, _ = load_contract(w3, load_json(ARTIFACT))
    snapshot = read_snapshot(db_path)
    workers = {w["worker_id"]: w for w in snapshot["workers"]}
    rows = []
    for task in snapshot["tasks"]:
        row = {"task_id": task["id"]}
        try:
            item = validate_task(task, workers[task["worker_id"]])
        except (InvalidSignature, ValueError, TypeError, KeyError):
            row["status"] = "INVALID_LOCAL_EVIDENCE"
        else:
            stored = tuple(contract.functions.completions(item.task_id).call())
            key = contract.functions.workerKeys(item.worker_id).call()
            if stored[-1] == bytes(32):
                row["status"] = "NOT_ANCHORED"
            elif stored == item.record and key == item.public_key:
                row["status"] = "VERIFIED_COMMITMENT"
            else:
                row["status"] = "MISMATCH"
        rows.append(row)
    return {
        "chain_id": w3.eth.chain_id,
        "contract": contract.address,
        "total_on_chain": contract.functions.totalCompleted().call(),
        "records": rows,
        "trust_model": "LOCAL_OPERATOR_ATTESTATION",
    }


def create_app(queue=None, admin_token=None, root=None):
    """Extend the existing API without modifying the worker protocol."""
    token = admin_token or os.environ.get("HELIOS_ADMIN_TOKEN")
    app = coordinator_app(queue, token)
    root = Path(root or Path.cwd())
    db_path = Path(os.environ.get("HELIOS_DB", root / "runtime/helios.sqlite3"))
    app.mount("/studio/assets", StaticFiles(directory=STATIC), name="studio-assets")

    def authorize(candidate):
        if not hmac.compare_digest(candidate.encode(), token.encode()):
            raise HTTPException(401, "Invalid operator token")

    @app.get("/studio", include_in_schema=False)
    def studio():
        return FileResponse(
            STATIC / "index.html", headers={"Cache-Control": "no-store"}
        )

    @app.get("/studio/research")
    def research(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        files = {
            "baselines": "scheduling_baselines.json",
            "failures": "scheduling_failures.json",
            "prediction": "prediction.json",
            "dqn": "dqn_evaluation.json",
        }
        return {
            key: load_json(root / "experiments/results" / filename)
            for key, filename in files.items()
        }

    @app.get("/studio/ledger")
    def ledger(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        return {
            "source": "LAST_SAVED_CLI_REPORT",
            "report": load_json(root / "runtime/ledger_report.json"),
        }

    @app.get("/studio/ledger/live")
    def ledger_live(x_helios_token: str = Header(default="")):
        authorize(x_helios_token)
        try:
            return live_ledger(db_path)
        except Exception as exc:
            raise HTTPException(
                503, "Live ledger unavailable. Check Anvil, deployment and database."
            ) from exc

    install_landing(app, token, root)
    install_research(app, authorize, root)
    return app
