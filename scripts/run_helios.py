"""Run the existing HELIOS development stack in one foreground terminal."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8000"


def port_in_use(port):
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_for(check, processes, seconds=45):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for name, process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited; inspect runtime/demo-logs/")
        if check():
            return
        time.sleep(0.5)
    raise RuntimeError("Service readiness timed out; inspect runtime/demo-logs/")


def healthy():
    try:
        with urlopen(URL + "/health", timeout=2) as response:
            return json.load(response).get("service") == "helios-coordinator"
    except (OSError, ValueError):
        return False


def workers_ready():
    request = Request(
        URL + "/network",
        headers={
            "X-Helios-Token": os.environ["HELIOS_ADMIN_TOKEN"],
        },
    )
    try:
        with urlopen(request, timeout=2) as response:
            workers = json.load(response)["workers"]
    except (OSError, ValueError, KeyError):
        return False
    online = {worker["worker_id"] for worker in workers if worker["online"]}
    return {"LOCAL-001", "LOCAL-002"}.issubset(online)


def stop_process(process):
    """Stop only a child process group created by this launcher."""
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    os.chdir(ROOT)
    os.umask(0o077)
    os.environ["PATH"] = (
        str(Path.home() / ".foundry/bin") + os.pathsep + os.environ["PATH"]
    )
    for path in (
        "runtime/admin.token",
        "runtime/helios.sqlite3",
        "runtime/worker-LOCAL-001.key",
        "runtime/worker-LOCAL-002.key",
        "runtime/anvil-state.json",
        "runtime/ledger_deployment.json",
        "experiments/models/predictor.joblib",
        "blockchain/out/ExecutionLedger.sol/ExecutionLedger.json",
    ):
        if not Path(path).is_file():
            raise RuntimeError(
                f"Missing {path}; recover the existing STEP 13/14 state first"
            )
    if not shutil.which("anvil"):
        raise RuntimeError("Anvil not found; install Foundry first")
    for port in (8000, 8545):
        if port_in_use(port):
            raise RuntimeError(
                f"Port {port} is occupied. Stop the existing service first."
            )
    os.environ["HELIOS_ADMIN_TOKEN"] = Path("runtime/admin.token").read_text().strip()
    os.environ["HELIOS_DB"] = "runtime/helios.sqlite3"
    os.environ["HELIOS_PREDICTOR"] = "experiments/models/predictor.joblib"
    logs = Path("runtime/demo-logs")
    logs.mkdir(exist_ok=True)
    processes = []

    def launch(name, command):
        with (logs / f"{name}.log").open("a") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        processes.append((name, process))
        print(f"Started {name}; log: {logs / (name + '.log')}", flush=True)

    try:
        launch(
            "anvil",
            [
                "anvil",
                "--host",
                "127.0.0.1",
                "--port",
                "8545",
                "--chain-id",
                "31337",
                "--state",
                "runtime/anvil-state.json",
                "--state-interval",
                "10",
                "--preserve-historical-states",
            ],
        )
        wait_for(lambda: port_in_use(8545), processes)
        from helios.ledger.cli import ARTIFACT, connect, load_contract

        load_contract(connect(), json.loads(ARTIFACT.read_text()))
        launch(
            "studio",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "helios.studio.app:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
        )
        wait_for(healthy, processes)
        for worker in ("LOCAL-001", "LOCAL-002"):
            launch(
                worker,
                [
                    sys.executable,
                    "-m",
                    "helios.agent.worker",
                    "--worker-id",
                    worker,
                    "--url",
                    URL,
                    "--assumed-power-watts",
                    "35",
                    "--carbon-intensity",
                    "650",
                ],
            )
        wait_for(workers_ready, processes)
        print(
            f"\nHELIOS-STUDIO: {URL}/studio\nPress Ctrl+C here to shut down the stack.",
            flush=True,
        )
        while True:
            for name, process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited; inspect {logs}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping HELIOS...", flush=True)
    finally:
        for name, process in reversed(processes):
            stop_process(process)
            print(f"Stopped {name}", flush=True)


if __name__ == "__main__":
    main()
