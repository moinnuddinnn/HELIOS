# HELIOS-LEDGER

This phase adds an operator-attested EVM audit ledger. Existing SQLite
completed tasks are read without modifying the database. Each report's
canonical SHA-256 digest, result digest, assignment binding and Ed25519
signature are revalidated before any transaction is submitted.

The operator registers each worker's Ed25519 public key and anchors a
completed task with its task, worker, attempt, specification and report
commitments. Task/worker/attempt IDs are SHA-256 hashes of their UTF-8 IDs.
The contract credits each task and attempt at most once. Repeated syncs
read and compare the existing record instead of sending duplicate writes.

## Run from the repository root

- `forge build --root blockchain`
- `forge test --root blockchain -vv`
- In another terminal: `anvil --host 127.0.0.1 --port 8545 --chain-id 31337 --state runtime/anvil-state.json --preserve-historical-states`
- `python -m helios.ledger.cli deploy` (once per chain)
- `python -m helios.ledger.cli sync` (after new completed jobs)
- `python -m helios.ledger.cli verify`

The deployment metadata and receipt report are kept under ignored runtime/.
Do not delete the chain state or deployment file if you want to retain the
ledger. Keep Anvil on localhost; its development keys are public.
Run one synchronization process at a time. If interrupted, rerun sync.
The verify command checks the available local completed records against
on-chain state and events; it is not a full audit of arbitrary external
records. A fresh chain may require a new deployment; retain the old state
and deployment metadata separately rather than silently replacing them.

## Trust boundary

The operator can commit arbitrary values directly to the contract. Ed25519
verification is performed in Python, not Solidity. The contract does not
prove workload execution, energy measurement accuracy, or physical identity.
Scheduling and leases remain off-chain. The ledger stores completed
execution attestations, not every intermediate task state. Contributions
are non-monetary counts, not cryptocurrency or carbon credits. Local Anvil
is not a multi-party decentralized or production-grade blockchain.
Synchronization is explicit, not automatic. SQLite and Ethereum cannot
be updated in one atomic transaction; idempotent reconciliation makes
retries possible. No report payloads or private keys are stored on-chain.
