# HELIOS-AGENT (Step 13)

Local research prototype: FastAPI coordinator and SQLite queue, one active
assignment per worker, admission token, per-worker bearer token, Ed25519
execution reports, retry leases, and SHA-256 canonical JSON commitments.
The actual benchmark runner comes from Step 10. Existing AI checkpoints are
not changed. Optionally set HELIOS_PREDICTOR to a trusted local Step 11 joblib
artifact. Learned ranking is used only when every candidate has comparable
predictions; otherwise scheduling is least-recently-assigned among online
eligible workers. Energy/carbon ranking currently accepts only explicit
constant-power estimates, not a mix of measurement boundaries.

Use on loopback only for this release. HTTP transmits credentials without
TLS; do not expose the server to the internet. Real remote use needs TLS,
secure worker enrollment, revocation, per-user access controls, and resource
isolation. Workers execute only three predefined CPU workloads, not arbitrary
commands. The 512 MB admission check is a coarse guard, not a memory sandbox.
Workers renew leases during execution; expired attempts cannot complete jobs.
Cleanup is triggered by worker polling or operator reads. Retries may repeat
physical execution, but accepted completion is unique. Reports attest origin
and integrity; they do not prove computation correctness or energy accuracy.
Multiple workers on a single physical machine share resources and may overlap
energy readings. Do not sum them as independent physical energy measurements.
Keep runtime/ and private keys out of Git. Blockchain integration is Step 14.
