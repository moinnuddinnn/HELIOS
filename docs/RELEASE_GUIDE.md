# HELIOS v0.1.0 — Release and demo checklist

## Existing installation

From the repository root, activate `.venv`. Finish running jobs, then stop the manually started workers, Studio/coordinator, and Anvil (Ctrl+C in their terminals). The launcher refuses occupied ports rather than killing unrelated services. It requires the existing database, keys, deployment, saved chain state and predictor. Do not delete `runtime/`, reset Anvil, redeploy the contract or regenerate worker identities. Do not publish the token or keys.

```sh
python scripts/run_helios.py
```

Keep this foreground terminal open. Open http://127.0.0.1:8000/studio. Authenticate with the local operator token. In a second activated terminal:

```sh
python scripts/smoke_helios.py
python scripts/release_summary.py
```

The smoke test submits a real MLP task, checks the signed report, synchronizes the ledger, and checks the task's live Ethereum commitment. It changes state by adding a task and, if necessary, ledger records. Repeating it submits a new task; repeating only `python -m helios.ledger.cli sync` is idempotent. Do not run multiple sync commands concurrently. Do not run the smoke test while another operator is submitting jobs if you want a clean demo.

Ctrl+C in the launcher terminal stops its child processes in reverse order. Finish tasks first. The launcher only manages processes it started, uses localhost, and keeps logs under `runtime/demo-logs/`. Anvil logs can contain development credentials; do not publish them. If a service fails, read its log locally. After shutdown, restart and re-run `python -m helios.ledger.cli verify` while Anvil is running to confirm persistence.

## Results and research interpretation

The committed `experiments/results/dqn_evaluation.json` compares seven policies on 30 synthetic workers, with 300 jobs each on three held-out seeds. Training used 60 episodes of 100 jobs and 1,550 gradient updates. The balanced policy earned the highest mean reward, while minimum energy and minimum carbon led their respective individual objectives. DQN completed all evaluated jobs but did not beat balanced on mean reward, energy, carbon or response time. This is a useful negative result; do not claim RL superiority.

The committed `prediction.json` selected the median baseline by grouped CV MAE. Held-out MAE was approximately 0.02792 seconds; MAPE was approximately 241.27%. No hardware energy measurements were available. These results motivate more heterogeneous benchmark data and improved workload features. Constant-power estimates are not measured energy. The simulator uses synthetic carbon profiles; neither official Indian grid integration nor live regional carbon data is present in this MVP.

## Jury demo sequence

1. Show the Studio command centre with actual online worker processes and existing jobs.
2. Explain power vs energy and the separate influence of carbon intensity using hypothetical inputs.
3. Open Research Lab; show the seven policies and the balanced scheduler's trade-off. Clearly label all results synthetic.
4. Submit a small MLP workload using the dashboard. Watch it complete and inspect its signed report and energy provenance.
5. Sync using the ledger CLI, reload receipts and verify the live commitment in Studio.
6. Explain that a signature identifies the report signer, and a commitment detects modification, not false physical measurements.
7. Explain future work: more physical devices, measured energy, credible temporal grid data, robust scheduling and independent ledger operators.

## Release gate

- Python regression suite and Ruff pass; Solidity tests pass.
- Live smoke command prints END-TO-END PASS.
- Browser demo works; chain persistence verified after restart.
- `git ls-files runtime/` prints nothing. Do not commit credentials or generated model binaries.
- Commit release automation and docs; only tag v0.1.0 after the gates pass.

The system uses centralized coordination and a local Ethereum development network. Two workers on one computer are independent software processes, not independent physical machines. The blockchain operator is trusted; computational correctness and telemetry accuracy are not proven on-chain. No real-world carbon savings or production security certification are claimed.
