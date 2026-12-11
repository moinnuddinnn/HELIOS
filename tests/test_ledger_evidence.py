import copy

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from helios.agent.protocol import canonical, digest
from helios.agent.store import Queue
from helios.ledger.cli import read_snapshot
from helios.ledger.evidence import anchor_evidence, collect_evidence, validate_task


@pytest.fixture
def completed(tmp_path):
    queue = Queue(tmp_path / "db.sqlite3")
    private = Ed25519PrivateKey.generate()
    worker = {
        "worker_id": "LOCAL-001",
        "public_key": private.public_key()
        .public_bytes(Encoding.Raw, PublicFormat.Raw)
        .hex(),
        "logical_cores": 4,
        "available_ram_mb": 2048,
    }
    queue.register(worker)
    spec = {
        "kind": "matrix_multiply",
        "size": 32,
        "iterations": 2,
        "threads": 1,
        "seed": 42,
        "deadline_seconds": 120,
        "mode": "fastest",
    }
    task_id = queue.submit(spec)
    assignment = queue.claim(worker["worker_id"])
    result = {
        "worker_id": worker["worker_id"],
        "workload_type": spec["kind"],
        "size": 32,
        "iterations": 2,
        "threads": 1,
        "seed": 42,
        "runtime_seconds": 0.1,
    }
    report = {
        "task_id": task_id,
        "worker_id": worker["worker_id"],
        "attempt_id": assignment["attempt_id"],
        "spec_hash": digest(spec),
        "result": result,
        "result_hash": digest(result),
    }
    queue.complete(
        task_id,
        worker["worker_id"],
        {
            "attempt_id": assignment["attempt_id"],
            "report": report,
            "signature": private.sign(canonical(report)).hex(),
        },
    )
    snapshot = read_snapshot(queue.path)
    return snapshot["tasks"][0], snapshot["workers"][0]


def test_valid_completed_record(completed):
    task, worker = completed
    assert validate_task(task, worker).report_hash.hex() == task["report_hash"]


def test_modified_report(completed):
    task, worker = completed
    task["report"]["result"]["runtime_seconds"] = 999
    with pytest.raises(ValueError):
        validate_task(task, worker)


def test_rehashed_tampering_still_invalid(completed):
    task, worker = completed
    task["report"]["result"]["runtime_seconds"] = 999
    task["report"]["result_hash"] = digest(task["report"]["result"])
    task["report_hash"] = digest(task["report"])
    with pytest.raises(InvalidSignature):
        validate_task(task, worker)


def test_wrong_assignment(completed):
    task, worker = completed
    task["attempt_id"] = "other"
    with pytest.raises(ValueError):
        validate_task(task, worker)


def test_noncompleted_rejected(completed):
    task, worker = completed
    task["state"] = "running"
    with pytest.raises(ValueError):
        validate_task(task, worker)


def test_collect_only_completed(completed):
    task, worker = completed
    other = copy.deepcopy(task)
    other["state"] = "running"
    assert len(collect_evidence({"workers": [worker], "tasks": [task, other]})) == 1


class Call:
    def __init__(self, function):
        self.function = function

    def call(self):
        return self.function()


class FakeContract:
    def __init__(self):
        self.functions = self
        self.keys = {}
        self.records = {}

    def completions(self, task_id):
        return Call(lambda: self.records.get(task_id, (bytes(32),) * 4))

    def workerKeys(self, worker_id):
        return Call(lambda: self.keys.get(worker_id, bytes(32)))

    def registerWorker(self, worker_id, key):
        return lambda: self.keys.update({worker_id: key})

    def recordExecution(self, task_id, *record):
        return lambda: self.records.update({task_id: record})


def test_idempotent_sync(completed):
    item = validate_task(*completed)
    contract = FakeContract()
    calls = []

    def send(function):
        calls.append(function)
        function()

    assert anchor_evidence(contract, item, send) == "recorded"
    assert anchor_evidence(contract, item, send) == "already_recorded"
    assert len(calls) == 2


def test_conflicting_key_rejected(completed):
    item = validate_task(*completed)
    contract = FakeContract()
    contract.keys[item.worker_id] = b"x" * 32
    with pytest.raises(ValueError, match="Conflicting"):
        anchor_evidence(contract, item, lambda f: f())


def test_conflicting_commitment_rejected(completed):
    item = validate_task(*completed)
    contract = FakeContract()
    contract.keys[item.worker_id] = item.public_key
    contract.records[item.task_id] = (*item.record[:3], b"x" * 32)
    with pytest.raises(ValueError, match="Conflicting"):
        anchor_evidence(contract, item, lambda f: f())
