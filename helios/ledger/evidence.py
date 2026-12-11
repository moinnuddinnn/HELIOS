"""Validate existing signed execution records before anchoring them."""

import hashlib
from dataclasses import dataclass

from helios.agent.protocol import digest, verify_report


def identifier(value: str) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("Missing identifier")
    return hashlib.sha256(value.encode()).digest()


def hash_bytes(value: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("Expected a 32-byte hexadecimal commitment")
    result = bytes.fromhex(value)
    if len(result) != 32 or result == bytes(32):
        raise ValueError("Invalid commitment")
    return result


@dataclass(frozen=True)
class Evidence:
    task_id: bytes
    worker_id: bytes
    attempt_id: bytes
    spec_hash: bytes
    report_hash: bytes
    public_key: bytes

    @property
    def record(self) -> tuple[bytes, ...]:
        return (self.worker_id, self.attempt_id, self.spec_hash, self.report_hash)


def validate_task(task: dict, worker: dict) -> Evidence:
    """Recheck report integrity, signature, identity and assignment bindings."""
    if task["state"] != "completed":
        raise ValueError("Only completed tasks can be anchored")
    report = task["report"]
    if not isinstance(report, dict):
        raise TypeError("Missing report")
    if task["worker_id"] != worker["worker_id"]:
        raise ValueError("Worker mismatch")
    expected = {
        "task_id": task["id"],
        "worker_id": task["worker_id"],
        "attempt_id": task["attempt_id"],
        "spec_hash": digest(task["spec"]),
    }
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Report assignment mismatch")
    if report["result_hash"] != digest(report["result"]):
        raise ValueError("Result hash mismatch")
    if task["report_hash"] != digest(report):
        raise ValueError("Report hash mismatch")
    verify_report(worker["public_key"], report, task["signature"])
    return Evidence(
        identifier(task["id"]),
        identifier(task["worker_id"]),
        identifier(task["attempt_id"]),
        hash_bytes(expected["spec_hash"]),
        hash_bytes(task["report_hash"]),
        hash_bytes(worker["public_key"]),
    )


def collect_evidence(snapshot: dict) -> list[tuple[str, Evidence]]:
    """Validate every completed report before submitting any transaction."""
    workers = {w["worker_id"]: w for w in snapshot["workers"]}
    return [
        (task["id"], validate_task(task, workers[task["worker_id"]]))
        for task in snapshot["tasks"]
        if task["state"] == "completed"
    ]


def anchor_evidence(contract, evidence: Evidence, send) -> str:
    """Idempotent reconciliation, rejecting conflicting on-chain state."""
    functions = contract.functions
    previous = tuple(functions.completions(evidence.task_id).call())
    key = functions.workerKeys(evidence.worker_id).call()
    if previous[-1] != bytes(32):
        if previous != evidence.record or key != evidence.public_key:
            raise ValueError("Conflicting on-chain evidence")
        return "already_recorded"
    if key == bytes(32):
        send(functions.registerWorker(evidence.worker_id, evidence.public_key))
    elif key != evidence.public_key:
        raise ValueError("Conflicting registered worker key")
    send(functions.recordExecution(evidence.task_id, *evidence.record))
    if tuple(functions.completions(evidence.task_id).call()) != evidence.record:
        raise ValueError("On-chain readback mismatch")
    return "recorded"
