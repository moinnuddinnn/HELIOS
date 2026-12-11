"""Worker CLI: pull jobs, renew leases, execute locally and sign reports."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import httpx
import psutil
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from helios.agent.protocol import Registration, canonical, digest
from helios.benchmark.hardware import discover_hardware


def post(client, path, body, token):
    response = client.post(path, json=body, headers={"X-Helios-Token": token})
    response.raise_for_status()
    return response.json()


def load_identity(client, args):
    path = Path("runtime") / f"worker-{args.worker_id}.key"
    if path.exists():
        if path.stat().st_mode & 0o077:
            raise RuntimeError(f"Restrict identity permissions: chmod 600 {path}")
        identity = json.loads(path.read_text())
        if identity["url"] != args.url:
            raise RuntimeError("Identity belongs to a different coordinator URL")
        return identity
    key = Ed25519PrivateKey.generate()
    public = (
        key.public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        .hex()
    )
    private = key.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    ).hex()
    hardware = discover_hardware()
    profile = Registration(
        worker_id=args.worker_id,
        public_key=public,
        cpu_model=hardware.cpu_model,
        logical_cores=hardware.logical_cores,
        total_ram_mb=hardware.total_ram_mb,
        available_ram_mb=hardware.available_ram_mb,
        assumed_power_watts=args.assumed_power_watts,
        carbon_intensity=args.carbon_intensity,
    ).model_dump()
    token = os.environ.get("HELIOS_ADMIN_TOKEN", "")
    response = post(client, "/workers/register", profile, token)
    identity = {
        "url": args.url,
        "token": response["token"],
        "private_key": private,
        "profile": profile,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as file:
        json.dump(identity, file)
    return identity


def heartbeat(client, prefix, token, task=None):
    return post(
        client,
        prefix + "/heartbeat",
        {
            "available_ram_mb": psutil.virtual_memory().available / 1024**2,
            "task_id": task["task_id"] if task else None,
            "attempt_id": task["attempt_id"] if task else None,
        },
        token,
    )["lease_valid"]


def execute(client, prefix, identity, task):
    token = identity["token"]
    worker_id = identity["profile"]["worker_id"]
    attempt = task["attempt_id"]
    task_url = prefix + "/tasks/" + task["task_id"]
    payload = {
        "spec": task["spec"],
        "worker_id": worker_id,
        "assumed_power_watts": identity["profile"]["assumed_power_watts"],
    }
    # Enforce an independent local execution timeout; no user-supplied commands.
    end = time.monotonic() + min(task["spec"]["deadline_seconds"], 120)
    process = subprocess.Popen(
        [sys.executable, "-m", "helios.agent.executor"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        input_text = json.dumps(payload)
        while True:
            if time.monotonic() >= end:
                raise TimeoutError("Local workload timeout")
            try:
                stdout, _stderr = process.communicate(input=input_text, timeout=2)
                break
            except subprocess.TimeoutExpired:
                input_text = None
                if not heartbeat(client, prefix, token, task):
                    raise RuntimeError("Assignment lease lost") from None
        if process.returncode != 0:
            raise RuntimeError("Benchmark process failed")
        result = json.loads(stdout)
        report = {
            "task_id": task["task_id"],
            "worker_id": worker_id,
            "attempt_id": attempt,
            "spec_hash": digest(task["spec"]),
            "result": result,
            "result_hash": digest(result),
        }
        key = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex(identity["private_key"])
        )
        signature = key.sign(canonical(report)).hex()
        response = post(
            client,
            task_url + "/complete",
            {
                "attempt_id": attempt,
                "report": report,
                "signature": signature,
            },
            token,
        )
        print(
            "COMPLETED",
            task["task_id"],
            "report_hash=",
            response["report_hash"],
            flush=True,
        )
    except (httpx.HTTPError, ValueError, RuntimeError, TimeoutError) as exc:
        print("ATTEMPT FAILED:", type(exc).__name__, flush=True)
        # Coordinator will reclaim the expired lease if the request fails.
        with suppress(httpx.HTTPError):
            post(
                client,
                task_url + "/fail",
                {"attempt_id": attempt, "reason": type(exc).__name__},
                token,
            )
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--assumed-power-watts", type=float, default=None)
    parser.add_argument("--carbon-intensity", type=float, default=None)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.worker_id) is None:
        parser.error("Invalid worker ID")
    args.url = args.url.rstrip("/")
    with httpx.Client(base_url=args.url, timeout=5) as client:
        identity = load_identity(client, args)
        token = identity["token"]
        prefix = "/workers/" + args.worker_id
        print("WORKER ONLINE:", args.worker_id, flush=True)
        while True:
            try:
                heartbeat(client, prefix, token)
                task = post(client, prefix + "/claim", {}, token)["assignment"]
                if task is not None:
                    print(
                        "EXECUTING", task["task_id"], task["spec"]["kind"], flush=True
                    )
                    execute(client, prefix, identity, task)
                else:
                    time.sleep(1)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 403):
                    raise
                print("HTTP retry:", exc.response.status_code, flush=True)
                time.sleep(2)
            except httpx.RequestError:
                print("Coordinator unavailable; retrying", flush=True)
                time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
