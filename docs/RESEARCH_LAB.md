# Research Laboratory

This page is a read-only React research workspace in `/studio`. It preserves the previous landing page, task APIs, and other Studio pages. It adds a fixed authenticated endpoint, `GET /studio/research/v2`, using the existing operator token through an in-memory event bridge. It does not expose arbitrary paths or run experiments. The old Fusion and Studio research endpoints remain unchanged.

## Build and enable

```sh
cd frontend/landing
npm exec -- vite build --config vite.research-lab.config.js
cd ../..
python scripts/enable_research_lab.py
```

Restart `python scripts/run_fusion.py` and choose Research laboratory. The installer patches the existing HTML and shared JS without replacing earlier page mounts. It also installs the new endpoint through the Studio application factory. The app.js and research assets use content-versioned URLs.

## Data

The endpoint reads fixed local files from `experiments/results`: benchmark_v2.json, prediction_v2.json, dqn_v2_evaluation.json, optimization_v2.json, trace_replay.json, and thread_scaling_v2.csv. Missing or unreadable reports are represented as unavailable. The page shows source JSON and never substitutes fake results. It reloads on entering the research section or pressing Reload reports. Session lock clears reports, including pending responses.

- Supervised AI: CV ranking by selected metric; model selection is not recalculated. Holdout results and group calibration are displayed separately. Runtime is converted to milliseconds in the UI.
- Reinforcement: scenario-specific mean metrics and recorded training history; phase/gap changes are shown, and reward is not directly comparable across different curriculum phases.
- Optimization: grid-model policy comparisons, sampled Pareto solutions (2D projection of the full objective set), and offline solver gaps. Offline policies have future-arrival information. No equivalence with RL failure/retry evaluation is implied.
- Benchmarks: measured runtime summaries and sampled peak RSS; median per-configuration thread speedup from the CSV. These are requested thread limits, not active CPU cores. Missing energy measurements remain unavailable.
- Trace replay: rescaled Alibaba arrival patterns and historical annual national electricity factor, not physical energy measurements or live city-level carbon intensity.

## Checks

```sh
node --test tests/js/test_research_lab.mjs
python -m pytest tests/test_research_v2.py
python -m ruff check helios/studio/research_v2.py helios/studio/app.py scripts/enable_research_lab.py tests/test_research_v2.py
```

The source archive includes no preview fixtures, trained models, credentials or synthetic result files. No new dependencies are required beyond the previous React/Vite and FastAPI installation.
