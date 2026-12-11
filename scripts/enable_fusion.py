"""Install the shared writer lock in the existing ledger CLI (idempotent)."""

from pathlib import Path


def main():
    path = Path("helios/ledger/cli.py")
    source = path.read_text()
    if "HELIOS_FUSION_WRITER_LOCK" in source:
        print("Ledger writer lock already installed")
        return
    marker = '\n\nif __name__ == "__main__":\n    main()'
    if source.count("\ndef main():") != 1 or source.count(marker) != 1:
        raise RuntimeError("Unexpected ledger CLI layout; refusing to modify it")
    source = source.replace("\ndef main():", "\ndef _main():", 1)
    wrapper = """

# HELIOS_FUSION_WRITER_LOCK: serialize all local ledger CLI transactions and reports.
def main():
    import fcntl  # noqa: PLC0415

    lock = Path("runtime/ledger-writer.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        _main()
"""
    source = source.replace(marker, wrapper + marker, 1)
    compile(source, str(path), "exec")
    path.write_text(source)
    print("Ledger writer lock installed")


if __name__ == "__main__":
    main()
