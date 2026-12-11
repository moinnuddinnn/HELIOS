"""Transactional SQLite worker registry and leased task queue."""

import hashlib
import hmac
import json
import math
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from helios.agent.protocol import canonical, digest, verify_report


class QueueError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Queue:
    def __init__(
        self, path, clock=time.time, lease_seconds=20, max_attempts=3, predictor=None
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.predictor = predictor
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS workers (
                id TEXT PRIMARY KEY, token_hash TEXT NOT NULL,
                profile TEXT NOT NULL, seen REAL NOT NULL,
                last_assignment REAL NOT NULL DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL,
                created REAL NOT NULL, deadline REAL NOT NULL,
                worker_id TEXT, attempt_id TEXT, lease REAL,
                attempts INTEGER NOT NULL DEFAULT 0, report TEXT,
                signature TEXT, report_hash TEXT, error TEXT,
                selection TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL,
                worker_id TEXT NOT NULL, started REAL NOT NULL,
                ended REAL, state TEXT NOT NULL, reason TEXT)""")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def register(self, profile):
        token = secrets.token_urlsafe(32)
        with self.transaction() as db:
            if db.execute(
                "SELECT 1 FROM workers WHERE id=?", (profile["worker_id"],)
            ).fetchone():
                raise QueueError(
                    409, "Worker already registered; retain local identity"
                )
            db.execute(
                "INSERT INTO workers VALUES (?,?,?,?,0)",
                (
                    profile["worker_id"],
                    token_hash(token),
                    canonical(profile).decode(),
                    self.clock(),
                ),
            )
        return token

    def authenticate(self, worker_id, token):
        with self.transaction() as db:
            row = db.execute(
                "SELECT token_hash FROM workers WHERE id=?", (worker_id,)
            ).fetchone()
        if row is None or not hmac.compare_digest(row[0], token_hash(token)):
            raise QueueError(401, "Invalid worker credentials")

    def _finish_attempt(self, db, task, now, reason):
        db.execute(
            "UPDATE attempts SET state=?,ended=?,reason=? WHERE id=?",
            ("failed", now, reason, task["attempt_id"]),
        )
        state = "queued"
        if now >= task["deadline"]:
            state = "expired"
        elif task["attempts"] >= self.max_attempts:
            state = "failed"
        db.execute(
            """UPDATE tasks SET state=?,worker_id=NULL,attempt_id=NULL,
                      lease=NULL,error=? WHERE id=?""",
            (state, reason, task["id"]),
        )

    def _reap(self, db, now):
        rows = db.execute(
            """SELECT * FROM tasks WHERE state='running'
                           AND (lease<=? OR deadline<=?)""",
            (now, now),
        ).fetchall()
        for task in rows:
            self._finish_attempt(db, task, now, "lease or deadline expired")
        db.execute(
            """UPDATE tasks SET state='expired',error='deadline expired'
                      WHERE state='queued' AND deadline<=?""",
            (now,),
        )

    def reap(self):
        with self.transaction() as db:
            self._reap(db, self.clock())

    def submit(self, spec):
        task_id = secrets.token_hex(16)
        now = self.clock()
        with self.transaction() as db:
            db.execute(
                """INSERT INTO tasks(id,spec,state,created,deadline)
                        VALUES (?,?,?,?,?)""",
                (
                    task_id,
                    canonical(spec).decode(),
                    "queued",
                    now,
                    now + spec["deadline_seconds"],
                ),
            )
        return task_id

    def heartbeat(self, worker_id, data):
        now = self.clock()
        self.reap()
        with self.transaction() as db:
            row = db.execute(
                "SELECT profile FROM workers WHERE id=?", (worker_id,)
            ).fetchone()
            profile = json.loads(row[0])
            profile["available_ram_mb"] = data["available_ram_mb"]
            db.execute(
                "UPDATE workers SET seen=?,profile=? WHERE id=?",
                (now, canonical(profile).decode(), worker_id),
            )
            if data["task_id"] is not None:
                changed = db.execute(
                    """UPDATE tasks SET lease=min(?,deadline)
                    WHERE id=? AND attempt_id=? AND worker_id=? AND state='running'
                    AND lease>? AND deadline>?""",
                    (
                        now + self.lease_seconds,
                        data["task_id"],
                        data["attempt_id"],
                        worker_id,
                        now,
                        now,
                    ),
                ).rowcount
                return changed == 1
        return True

    def _select(self, candidates, spec):
        # Prefer learned predictions only when every candidate has comparable data.
        if self.predictor is not None:
            try:
                scores = [self.predictor(profile, spec) for _, profile in candidates]
                if all(
                    score is not None and math.isfinite(score) and score >= 0
                    for score in scores
                ):
                    index = min(range(len(scores)), key=scores.__getitem__)
                    return candidates[index][0], "ml_" + spec["mode"]
            except (ValueError, KeyError, TypeError):
                pass
        return candidates[0][0], "fair_available_fallback"

    def claim(self, worker_id):
        now = self.clock()
        with self.transaction() as db:
            self._reap(db, now)
            rows = db.execute(
                """SELECT * FROM workers WHERE seen>?
                AND id NOT IN (SELECT worker_id FROM tasks WHERE state='running')
                ORDER BY last_assignment,id""",
                (now - self.lease_seconds,),
            ).fetchall()
            for task in db.execute(
                "SELECT * FROM tasks WHERE state='queued' ORDER BY created,id"
            ).fetchall():
                spec = json.loads(task["spec"])
                candidates = []
                for row in rows:
                    profile = json.loads(row["profile"])
                    if (
                        profile["logical_cores"] >= spec["threads"]
                        and profile["available_ram_mb"] >= 512
                    ):
                        candidates.append((row["id"], profile))
                if not candidates:
                    continue
                selected, method = self._select(candidates, spec)
                if selected != worker_id:
                    continue
                attempt = secrets.token_hex(16)
                lease = min(now + self.lease_seconds, task["deadline"])
                db.execute(
                    """UPDATE tasks SET state='running',worker_id=?,
                    attempt_id=?,lease=?,attempts=attempts+1,selection=?,error=NULL
                    WHERE id=?""",
                    (worker_id, attempt, lease, method, task["id"]),
                )
                db.execute(
                    "INSERT INTO attempts VALUES (?,?,?,?,NULL,'running',NULL)",
                    (attempt, task["id"], worker_id, now),
                )
                db.execute(
                    "UPDATE workers SET last_assignment=? WHERE id=?", (now, worker_id)
                )
                return {
                    "task_id": task["id"],
                    "attempt_id": attempt,
                    "spec": spec,
                    "deadline": task["deadline"],
                    "selection": method,
                }
        return None

    def _active(self, db, task_id, worker_id, attempt_id, now):
        task = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
        if task is None:
            raise QueueError(404, "Unknown task")
        if (
            task["state"] != "running"
            or task["worker_id"] != worker_id
            or task["attempt_id"] != attempt_id
            or task["lease"] <= now
            or task["deadline"] <= now
        ):
            raise QueueError(409, "Stale or invalid assignment")
        return task

    def fail(self, task_id, worker_id, attempt_id, reason):
        self.reap()
        with self.transaction() as db:
            now = self.clock()
            task = self._active(db, task_id, worker_id, attempt_id, now)
            self._finish_attempt(db, task, now, reason)

    def complete(self, task_id, worker_id, completion):
        self.reap()
        with self.transaction() as db:
            now = self.clock()
            task = self._active(db, task_id, worker_id, completion["attempt_id"], now)
            report = completion["report"]
            spec = json.loads(task["spec"])
            expected = {
                "task_id": task_id,
                "worker_id": worker_id,
                "attempt_id": task["attempt_id"],
                "spec_hash": digest(spec),
            }
            if any(report.get(key) != value for key, value in expected.items()):
                raise QueueError(422, "Report does not bind to active assignment")
            result = report.get("result")
            try:
                if not isinstance(result, dict) or report.get("result_hash") != digest(
                    result
                ):
                    raise ValueError("Invalid result commitment")
                if (
                    result.get("worker_id") != worker_id
                    or result.get("workload_type") != spec["kind"]
                ):
                    raise ValueError("Wrong result identity")
                if any(
                    result.get(key) != spec[key]
                    for key in ("size", "iterations", "threads", "seed")
                ):
                    raise ValueError("Wrong result parameters")
                runtime = result["runtime_seconds"]
                if (
                    not isinstance(runtime, (int, float))
                    or not math.isfinite(runtime)
                    or runtime <= 0
                ):
                    raise ValueError("Invalid runtime")
                profile = json.loads(
                    db.execute(
                        "SELECT profile FROM workers WHERE id=?", (worker_id,)
                    ).fetchone()[0]
                )
                verify_report(profile["public_key"], report, completion["signature"])
            except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
                raise QueueError(422, "Invalid execution report or signature") from exc
            db.execute(
                """UPDATE tasks SET state='completed',lease=NULL,report=?,
                       signature=?,report_hash=? WHERE id=?""",
                (
                    canonical(report).decode(),
                    completion["signature"],
                    digest(report),
                    task_id,
                ),
            )
            db.execute(
                "UPDATE attempts SET state='completed',ended=? WHERE id=?",
                (now, task["attempt_id"]),
            )
        return digest(report)

    def snapshot(self):
        with self.transaction() as db:
            now = self.clock()
            self._reap(db, now)
            workers = [
                dict(
                    json.loads(row["profile"]),
                    online=(now - row["seen"] < self.lease_seconds),
                )
                for row in db.execute("SELECT * FROM workers ORDER BY id")
            ]
            tasks = []
            for row in db.execute("SELECT * FROM tasks ORDER BY created,id"):
                task = dict(row)
                task["spec"] = json.loads(task["spec"])
                if task["report"] is not None:
                    task["report"] = json.loads(task["report"])
                tasks.append(task)
            attempts = [
                dict(row)
                for row in db.execute("SELECT * FROM attempts ORDER BY started,id")
            ]
        return {"workers": workers, "tasks": tasks, "attempts": attempts}
