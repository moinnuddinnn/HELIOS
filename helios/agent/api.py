"""FastAPI coordinator for trusted, allowlisted HELIOS workers."""

import hmac
import os
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse

from helios.agent.protocol import Completion, Failure, Heartbeat, Registration, Spec
from helios.agent.store import Queue, QueueError


def load_predictor(path):
    """Load only a trusted local HELIOS-PREDICT artifact."""
    import joblib

    from helios.prediction.inference import predict_workload

    bundle = joblib.load(path)

    def predict(profile, spec):
        request = {
            **{
                k: profile[k]
                for k in ("worker_id", "cpu_model", "logical_cores", "total_ram_mb")
            },
            "workload_type": spec["kind"],
            **{k: spec[k] for k in ("size", "iterations", "threads")},
        }
        result = predict_workload(
            bundle, request, profile["assumed_power_watts"], profile["carbon_intensity"]
        )
        key = {
            "fastest": "predicted_runtime_seconds",
            "energy": "predicted_energy_joules",
            "carbon": "predicted_emissions_grams",
        }[spec["mode"]]
        # Do not compare measured-domain ML energy with assumed device energy.
        if (
            spec["mode"] != "fastest"
            and result["energy_method"] != "ESTIMATED_CONSTANT_POWER"
        ):
            return None
        return result[key]

    return predict


def create_app(queue=None, admin_token=None):
    admin_token = admin_token or os.environ.get("HELIOS_ADMIN_TOKEN")
    if not admin_token or len(admin_token) < 24:
        raise RuntimeError(
            "Set HELIOS_ADMIN_TOKEN to a random secret of at least 24 characters"
        )
    if queue is None:
        model = os.environ.get("HELIOS_PREDICTOR")
        queue = Queue(
            Path(os.environ.get("HELIOS_DB", "runtime/helios.sqlite3")),
            predictor=load_predictor(model) if model else None,
        )
    app = FastAPI(title="HELIOS Coordinator", version="0.1.0")

    @app.exception_handler(QueueError)
    async def queue_error(_request, exc):
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    def authorize_admin(token):
        if not hmac.compare_digest(token.encode(), admin_token.encode()):
            raise HTTPException(401, "Invalid operator token")

    def authorize_worker(worker_id, token):
        queue.authenticate(worker_id, token)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "helios-coordinator"}

    @app.post("/workers/register", status_code=201)
    def register(profile: Registration, x_helios_token: str = Header(default="")):
        authorize_admin(x_helios_token)
        return {
            "worker_id": profile.worker_id,
            "token": queue.register(profile.model_dump()),
        }

    @app.post("/workers/{worker_id}/heartbeat")
    def heartbeat(
        worker_id: str, body: Heartbeat, x_helios_token: str = Header(default="")
    ):
        authorize_worker(worker_id, x_helios_token)
        return {"lease_valid": queue.heartbeat(worker_id, body.model_dump())}

    @app.post("/workers/{worker_id}/claim")
    def claim(worker_id: str, x_helios_token: str = Header(default="")):
        authorize_worker(worker_id, x_helios_token)
        return {"assignment": queue.claim(worker_id)}

    @app.post("/tasks", status_code=201)
    def submit(spec: Spec, x_helios_token: str = Header(default="")):
        authorize_admin(x_helios_token)
        return {"task_id": queue.submit(spec.model_dump())}

    @app.post("/workers/{worker_id}/tasks/{task_id}/complete")
    def complete(
        worker_id: str,
        task_id: str,
        body: Completion,
        x_helios_token: str = Header(default=""),
    ):
        authorize_worker(worker_id, x_helios_token)
        return {"report_hash": queue.complete(task_id, worker_id, body.model_dump())}

    @app.post("/workers/{worker_id}/tasks/{task_id}/fail")
    def fail(
        worker_id: str,
        task_id: str,
        body: Failure,
        x_helios_token: str = Header(default=""),
    ):
        authorize_worker(worker_id, x_helios_token)
        queue.fail(task_id, worker_id, body.attempt_id, body.reason)
        return {"status": "recorded"}

    @app.get("/network")
    def network(x_helios_token: str = Header(default="")):
        authorize_admin(x_helios_token)
        return queue.snapshot()

    return app
