# HELIOS hardware benchmarks v2

Run from the repository root in its virtual environment. Stop other HELIOS
services first; keep the machine plugged in and use one collector at a time.

```sh
python scripts/collect_benchmarks_v2.py --limit 6 --threads 1 --repetitions 1 --output datasets/processed/bench_v2_pilot.csv
python scripts/collect_benchmarks_v2.py
python scripts/analyze_benchmarks_v2.py
```

The full design has 48 workload/size/iteration combinations, three requested
thread limits and eight repetitions, for 1,152 batch observations. Eight
repetitions are not eight independent hardware configurations. Each repeated
batch is timed and divided by its invocation count. Preparation and calibration
are outside the recorded runtime; model fitting and test-set scoring are inside.
Convolution is a numerical 3x3 kernel inference primitive, not a trained CNN.
FFT and SVM may not benefit from BLAS thread settings. Thread settings are
requested limits, not measurements of actual parallelism. Complexity proxies
are workload-specific and are not measured FLOP counts.

The collector writes an immutable-settings manifest and flushes completed rows.
Run the identical command to resume after Ctrl+C; use a different output path
for different settings or hardware. Do not run concurrent collectors on one
file. Abrupt power loss may require repairing a partial CSV row. Calibration
counts are reused from completed rows. Package versions and hardware metadata
are recorded. A completed run records the CSV SHA-256. The source CSV and its
manifest should travel together. No worker credentials are included.

Sampled process RSS includes interpreter, libraries and retained allocations;
short peaks between samples can be missed. It is not isolated job memory.
CPU time includes measurement overhead; temperature readings are optional.
RAPL, if readable, represents one CPU package and includes background activity;
the existing counter helper assumes at most one rollover. It does not measure
whole-device or wall-plug energy. No constant-power values are substituted.
A blank energy observation is unavailable, not zero. Keep the old dataset and
trained models unchanged. Use grouped holdouts by workload configuration in
future model evaluation; do not randomly split repeated rows.
