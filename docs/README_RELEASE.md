# HELIOS

**Energy-aware distributed AI computing and blockchain-audited execution.**

HELIOS is an experimental research prototype investigating how computational workloads can be assigned to heterogeneous resources while balancing response time, energy, estimated emissions and reliability. It combines a discrete-event simulator with a real CPU workload execution network and an Ethereum evidence ledger.

## Architecture

```mermaid
flowchart TD
    A[HELIOS Studio] --> B[FastAPI coordinator]
    B --> C[SQLite task queue and leases]
    D[Local benchmark data] --> E[Supervised workload predictor]
    E --> B
    C --> F[Worker agents]
    F --> G[Ed25519 signed execution reports]
    G --> C
    C --> H[Operator evidence validation and sync]
    H --> I[Solidity execution ledger on Anvil]
    J[Synthetic simulation] --> K[Six conventional policies and DQN]
    K --> L[Research reports]
    L --> A
```

## Components

| Component | Role |
| --- | --- |
| HELIOS-SIM | Heterogeneous synthetic network, queues, deadlines, failure retries |
| HELIOS-BENCH | Local CPU workloads, runtime measurements, energy provenance |
| HELIOS-PREDICT | Median, linear, Random Forest and MLP regression comparisons |
| HELIOS-SCHED / RL | Greedy objectives and masked Deep Q-learning |
| HELIOS-AGENT | Authenticated worker processes and signed reports |
| HELIOS-LEDGER | Operator-authorized Ethereum commitments and unique contribution credits |
| HELIOS-STUDIO | Local dashboard and research explorer |

## Setup

Python 3.11 or 3.12 is recommended. Use a CPU-compatible PyTorch install and Foundry (Forge, Anvil, Cast). From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install gymnasium
forge build --root blockchain
python -m pytest
forge test --root blockchain
```

For the existing initialized hackathon installation, run:

```bash
python scripts/run_helios.py
```

Open http://127.0.0.1:8000/studio and use the local operator token. In a second activated terminal, `python scripts/smoke_helios.py` exercises the full execution and ledger path. Ctrl+C in the launcher terminal stops its services. The launcher expects the existing private runtime state; it is not a fresh-install initializer. For first-time initialization, see the component docs below. Rebuild the predictor from trusted local data before starting the coordinator.

## Reproducible experiments

```bash
python scripts/collect_benchmarks.py --repeats 3 --threads 1 4
python scripts/train_predictor.py
python scripts/train_dqn.py --workers 30 --episodes 60 --jobs 100 --eval-jobs 300 --eval-seeds 142 143 144
python scripts/release_summary.py
```

Benchmark collection replaces the target CSV. Use `--output` to preserve prior results. Hardware runtime measurements will vary. DQN training uses synthetic workloads and carbon profiles. See the committed experimental reports and model card for the observed results.

The initial held-out scheduling experiment favored the balanced heuristic on the shared objective; DQN did not beat it. The initial physical runtime model selected the median baseline and had high relative error. No physical energy measurements were available in the initial prediction dataset. These are preliminary results, not evidence of real-world carbon reduction.

## Documentation

- [Distributed workers](docs/DISTRIBUTED_WORKERS.md)
- [Blockchain](docs/BLOCKCHAIN.md)
- [Dashboard](docs/STUDIO.md)
- [Model card](docs/MODEL_CARD.md)
- [Reinforcement learning](docs/REINFORCEMENT_LEARNING.md)
- [Benchmark data](datasets/benchmarks/README.md)
- [Release and demonstration guide](docs/RELEASE_GUIDE.md)

## Scope and trust boundaries

The MVP has a centralized coordinator and local Anvil development ledger, not a decentralized production network. Real workloads run on allowlisted CPU workers; two local agents share one physical computer. DQN runs in simulation. Energy can be hardware-reported, estimated or unavailable; carbon intensity may be hypothetical. Signed reports and on-chain commitments establish origin and integrity under operator trust, not physical truth or independently verified neural training. No production security, billing or certified carbon claims are made.

Keep all runtime credentials, private keys and chain state out of Git. Do not expose the development RPC or coordinator to the public internet.
