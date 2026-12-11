"""Reconcile completed SQLite evidence with the existing local Ethereum ledger."""

import argparse
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from helios.ledger.cli import read_snapshot, write_json


def fingerprint(snapshot):
    return tuple(sorted((t["id"], t["report_hash"]) for t in snapshot["tasks"]))


def reconcile(db, status, interval=5, refresh=60):
    previous = None
    last_sync = 0.0
    failures = 0
    while True:
        try:
            key = fingerprint(read_snapshot(db))
            now = time.monotonic()
            if not key:
                write_json(
                    status, {"state": "IDLE", "checked_at": time.time(), "completed": 0}
                )
            elif key != previous or now - last_sync >= refresh:
                write_json(
                    status,
                    {
                        "state": "SYNCING",
                        "checked_at": time.time(),
                        "completed": len(key),
                    },
                )
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "helios.ledger.cli",
                        "sync",
                        "--db",
                        str(db),
                    ],
                    check=True,
                    timeout=180,
                )
                previous = key
                last_sync = time.monotonic()
                write_json(
                    status,
                    {
                        "state": "VERIFIED",
                        "checked_at": time.time(),
                        "completed": len(key),
                    },
                )
            failures = 0
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            subprocess.SubprocessError,
            sqlite3.Error,
        ) as exc:
            failures += 1
            # A failed sync must never be mistaken for a verified report.
            previous = None
            write_json(
                status,
                {
                    "state": "RETRY",
                    "checked_at": time.time(),
                    "error_type": type(exc).__name__,
                    "consecutive_failures": failures,
                },
            )
            print(f"Ledger reconciliation retry: {type(exc).__name__}", flush=True)
        time.sleep(min(60, interval * 2 ** min(failures, 4)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("runtime/helios.sqlite3"))
    parser.add_argument(
        "--status", type=Path, default=Path("runtime/fusion-anchor.json")
    )
    args = parser.parse_args()
    try:
        reconcile(args.db, args.status)
    except KeyboardInterrupt:
        write_json(args.status, {"state": "STOPPED", "checked_at": time.time()})


if __name__ == "__main__":
    main()
