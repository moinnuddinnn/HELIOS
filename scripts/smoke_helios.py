"""Submit a real ML workload and verify its signed Ethereum commitment."""

import subprocess
import sys
import time
from pathlib import Path

import httpx

from helios.ledger.evidence import validate_task

URL = "http://127.0.0.1:8000"


def main():
    token = Path("runtime/admin.token").read_text().strip()
    with httpx.Client(
        base_url=URL, headers={"X-Helios-Token": token}, timeout=15
    ) as client:
        response = client.get("/network")
        response.raise_for_status()
        if not any(w["online"] for w in response.json()["workers"]):
            raise RuntimeError("No online workers; check the launcher logs")
        response = client.post(
            "/tasks",
            json={
                "kind": "train_mlp",
                "size": 64,
                "iterations": 15,
                "threads": 1,
                "deadline_seconds": 120,
                "mode": "fastest",
            },
        )
        response.raise_for_status()
        task_id = response.json()["task_id"]
        print("SUBMITTED:", task_id, flush=True)
        deadline = time.monotonic() + 140
        while time.monotonic() < deadline:
            response = client.get("/network")
            response.raise_for_status()
            snapshot = response.json()
            task = next(t for t in snapshot["tasks"] if t["id"] == task_id)
            if task["state"] == "completed":
                worker = next(
                    w
                    for w in snapshot["workers"]
                    if w["worker_id"] == task["worker_id"]
                )
                evidence = validate_task(task, worker)
                print("SIGNED REPORT VERIFIED:", evidence.report_hash.hex(), flush=True)
                result = task["report"]["result"]
                print("Runtime:", result["runtime_seconds"], "seconds")
                print("Accuracy:", result.get("accuracy"))
                print("Energy method:", result["energy_method"], flush=True)
                break
            if task["state"] in {"expired", "failed", "cancelled"}:
                raise RuntimeError(f"Task ended in state {task['state']}")
            time.sleep(1)
        else:
            raise TimeoutError("Task did not complete before smoke-test timeout")
        for command in ("sync", "verify"):
            subprocess.run(
                [sys.executable, "-m", "helios.ledger.cli", command], check=True
            )
        response = client.get("/studio/ledger/live")
        response.raise_for_status()
        record = next(r for r in response.json()["records"] if r["task_id"] == task_id)
        if record["status"] != "VERIFIED_COMMITMENT":
            raise RuntimeError(f"Live commitment check failed: {record['status']}")
        print("END-TO-END PASS:", task_id, flush=True)


if __name__ == "__main__":
    main()
