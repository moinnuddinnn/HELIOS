# HELIOS-PREDICT v2

Runtime prediction of calibrated CPU benchmark invocations, separate from v1's operational predictor. Run `python scripts/train_predictor_v2.py` from the repository root with the completed v2 CSV and manifest. The CSV SHA-256 and observation count are checked. `--core-only` excludes optional PyTorch and XGBoost candidates. The default includes those candidates if importable; install PyTorch via the existing `rl` extra, and XGBoost separately if desired. CPU training only. Report includes package versions and data hash. Do not load untrusted joblib artifacts.

## Evaluation design

The 48 workload-type/size/iteration groups are partitioned by workload type: four fit groups, two calibration groups, two final test groups per type. Each group contains all requested thread counts and repetitions. Within fit, four-fold CV holds out one group per workload per fold. Candidate selection minimizes the mean absolute natural-log runtime error across validation folds, with fixed hyperparameters. The test set and calibration set are not used for model selection or fitting. The saved model remains fit-only (not refit on test or calibration). Never select a different seed or model based on test results and then present that test as independent.

Inputs: workload category, size, iteration count, requested threads, existing deterministic algorithmic complexity proxy, and their log/category interactions. Hardware identity is a support restriction, not a feature learned across devices. No post-execution features, batch length, memory telemetry, temperatures, accuracy, or measured runtimes are predictors. Log-target regression emphasizes multiplicative error across scales, not only seconds. Models: global median, workload/thread median, complexity ridge, random forest, histogram gradient boosting, optional PyTorch MLP and XGBoost. Report also includes absolute-time MAE/RMSE and percentage errors.

## Uncertainty

For each of 12 calibration groups take the maximum absolute log residual. Use order statistic ceil((n+1)*0.90), which is the maximum for n=12. Apply the resulting symmetric log radius to the point prediction. Under exchangeable groups this is the split-conformal construction for simultaneous coverage within an unseen group. The workload-stratified, finite fixed benchmark grid and limited single-device calibration do not establish exchangeability or a universal coverage guarantee. Report both held-out observation and whole-group empirical coverage. Wide intervals are possible. These are not confidence intervals for a conditional mean and not a deadline guarantee.

## Usage

```
python scripts/train_predictor_v2.py
python scripts/predict_v2.py --kind matrix_multiply --size 512 --iterations 4 --threads 1 2 4
```

Only catalogued workload/size/iteration/thread combinations on the recorded worker identity are supported. Worker identity alone cannot attest hardware; use only on the actual profiled device. The catalog contains feature metadata for the held-out configurations, not their outcomes; the prediction result identifies the configuration's partition. Predictions are warmed invocation time, not job preparation, queueing or HTTP overhead. No real energy prediction is trained. Existing v1 worker scheduling and dashboard are unchanged. Future work: independently collected device and session holdouts, richer load features, then calibrated physical-energy measurements.
