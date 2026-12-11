"""Deploy, synchronize and verify HELIOS on a local Anvil development chain."""

import argparse
import json
import sqlite3
from pathlib import Path

from helios.ledger.evidence import anchor_evidence, collect_evidence

RPC = "http://127.0.0.1:8545"
ARTIFACT = Path("blockchain/out/ExecutionLedger.sol/ExecutionLedger.json")
DEPLOYMENT = Path("runtime/ledger_deployment.json")
REPORT = Path("runtime/ledger_report.json")


def read_snapshot(path: Path) -> dict:
    """Read the existing database without modifying or reaping tasks."""
    if not path.is_file():
        raise ValueError(f"Database not found: {path}")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        workers = [
            json.loads(row["profile"])
            for row in db.execute("SELECT profile FROM workers")
        ]
        tasks = []
        for row in db.execute(
            "SELECT * FROM tasks WHERE state='completed' ORDER BY created,id"
        ):
            task = dict(row)
            task["spec"] = json.loads(task["spec"])
            task["report"] = json.loads(task["report"])
            tasks.append(task)
        db.rollback()
    db.close()
    return {"workers": workers, "tasks": tasks}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def connect():
    from web3 import Web3

    w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 10}))
    if not w3.is_connected():
        raise RuntimeError("Anvil not reachable at 127.0.0.1:8545")
    if w3.eth.chain_id != 31337 or "anvil" not in w3.client_version.lower():
        raise RuntimeError("Expected local Anvil with chain ID 31337")
    return w3


def receipt_for(w3, tx):
    receipt = w3.eth.wait_for_transaction_receipt(tx, timeout=30)
    if receipt.status != 1:
        raise RuntimeError("Ethereum transaction reverted")
    print(f"TX {tx.to_0x_hex()} | block {receipt.blockNumber} | gas {receipt.gasUsed}")
    return receipt


def deploy(w3, artifact):
    if DEPLOYMENT.exists():
        raise RuntimeError(
            "Deployment already exists. Use sync or verify; do not overwrite it."
        )
    account = w3.eth.accounts[0]
    factory = w3.eth.contract(
        abi=artifact["abi"], bytecode=artifact["bytecode"]["object"]
    )
    receipt = receipt_for(w3, factory.constructor().transact({"from": account}))
    address = receipt.contractAddress
    write_json(
        DEPLOYMENT,
        {
            "chain_id": w3.eth.chain_id,
            "address": address,
            "operator": account,
            "deployment_block": receipt.blockNumber,
            "transaction_hash": receipt.transactionHash.to_0x_hex(),
            "code_hash": w3.keccak(w3.eth.get_code(address)).to_0x_hex(),
        },
    )
    print("LEDGER DEPLOYED:", address)


def load_contract(w3, artifact):
    config = json.loads(DEPLOYMENT.read_text())
    address = w3.to_checksum_address(config["address"])
    code = w3.eth.get_code(address)
    if not code or w3.keccak(code).to_0x_hex() != config["code_hash"]:
        raise RuntimeError("Deployment missing or different: check your Anvil state")
    contract = w3.eth.contract(address=address, abi=artifact["abi"])
    if contract.functions.operator().call() != config["operator"]:
        raise RuntimeError("Ledger operator mismatch")
    return contract, config


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["deploy", "sync", "verify"])
    parser.add_argument("--db", type=Path, default=Path("runtime/helios.sqlite3"))
    args = parser.parse_args()
    w3 = connect()
    artifact = json.loads(ARTIFACT.read_text())
    if args.command == "deploy":
        deploy(w3, artifact)
        return
    contract, config = load_contract(w3, artifact)
    evidence = collect_evidence(read_snapshot(args.db))
    if not evidence:
        raise RuntimeError("No completed jobs found; finish a STEP 13 workload first")

    def send(function):
        return receipt_for(w3, function.transact({"from": config["operator"]}))

    if args.command == "sync":
        for task_id, item in evidence:
            print(task_id, anchor_evidence(contract, item, send))

    rows = []
    for task_id, item in evidence:
        stored = tuple(contract.functions.completions(item.task_id).call())
        key = contract.functions.workerKeys(item.worker_id).call()
        if stored != item.record or key != item.public_key:
            raise RuntimeError(f"On-chain verification failed: {task_id}")
        events = contract.events.ExecutionRecorded().get_logs(
            from_block=config["deployment_block"],
            to_block="latest",
            argument_filters={"taskId": item.task_id},
        )
        if len(events) != 1:
            raise RuntimeError(f"Expected exactly one event: {task_id}")
        event = events[0]
        receipt = w3.eth.get_transaction_receipt(event.transactionHash)
        if receipt.status != 1:
            raise RuntimeError("Invalid execution receipt")
        rows.append(
            {
                "task_id": task_id,
                "report_hash": item.report_hash.hex(),
                "worker_id_hash": item.worker_id.hex(),
                "transaction_hash": event.transactionHash.to_0x_hex(),
                "block_number": event.blockNumber,
                "gas_used": receipt.gasUsed,
                "status": "VERIFIED_COMMITMENT",
            }
        )
        print("VERIFIED:", task_id, event.transactionHash.to_0x_hex())
    total = contract.functions.totalCompleted().call()
    write_json(
        REPORT,
        {
            "chain_id": w3.eth.chain_id,
            "contract": contract.address,
            "total_on_chain": total,
            "verified_local_tasks": len(rows),
            "records": rows,
            "trust_model": "LOCAL_OPERATOR_ATTESTATION",
        },
    )
    print("TOTAL ON CHAIN:", total)
    print("VERIFIED LOCAL TASKS:", len(rows))
    print("REPORT:", REPORT)


# HELIOS_FUSION_WRITER_LOCK: serialize all local ledger CLI transactions and reports.
def main():
    import fcntl

    lock = Path("runtime/ledger-writer.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        _main()


if __name__ == "__main__":
    main()
