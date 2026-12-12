# Task Explorer

Build only this page from `frontend/landing`:

```sh
npm exec -- vite build --config vite.task-explorer.config.js
```

From the repository root run `python scripts/enable_task_explorer.py`, then start `python scripts/run_fusion.py`. The installer preserves the legacy task select/detail elements for existing links from Command Centre, Submit Workload and Worker Network. It adds an authenticated read-only bridge to `/studio/ledger/live` and content-versioned asset URLs. No token is stored by the React component. Existing Studio routes and other pages are preserved. The old task panels remain available if the new bundle does not mount.

Task Explorer consumes the existing `/network` snapshots: tasks, attempt timestamps, accepted signed reports and worker identity references. The lifecycle is not a fabricated percentage or live CPU utilization. A local accepted report does not establish an Ethereum commitment. Clicking Verify on-chain requests the existing ledger readback (which checks completed records in the database); results are shown for the selected task and represent the last check, not a continuously monitored status. There is no signing or transaction submission from this page. Attempt wall time and benchmark runtime differ. Energy is labeled by recorded measurement method. Demo Lab records do not appear here.

Run `node --test tests/js/test_task_explorer.mjs`, `node --check helios/studio/static/app.js`, and the existing Python regression suite. Check cross-page task links, failed task attempts and live commitment verification with Anvil running. Locking must clear visible protected task data. The browser fixture uses sample data, not the real chain.
