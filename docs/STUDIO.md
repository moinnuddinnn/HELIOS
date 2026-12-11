# HELIOS-STUDIO

Run from the project root using `python -m uvicorn helios.studio.app:create_app --factory --host 127.0.0.1 --port 8000` after exporting the same HELIOS_ADMIN_TOKEN, HELIOS_DB and HELIOS_PREDICTOR as the existing coordinator. This factory extends the original API; do not run both servers on the same port. Open http://127.0.0.1:8000/studio and enter the existing operator token. The browser holds it in memory only. Do not expose the local HTTP server or Anvil to untrusted networks.

The dashboard polls the existing network endpoint every three seconds and submits allowlisted workloads through the original task API. Actual worker reports are separate from synthetic experiment reports. Energy is grouped by measurement method and boundary. Offline workers are shown, not treated as simulated nodes. The existing database is reused.

Research reports are read from experiments/results. Missing reports are explicitly unavailable. The blockchain view displays the last saved CLI receipt report and a separate on-demand live readback of contract storage and worker signatures. Live readback does not submit transactions or verify event receipts; use the CLI sync and verify commands for new anchors and event/receipt verification. The local operator and hardware telemetry trust limitations remain unchanged.

No frontend build or internet access is required for the static assets. This source-tree dashboard is an experimental operator interface, not a public multi-tenant deployment.
