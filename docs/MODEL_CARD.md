# HELIOS-PREDICT — Model Card

## Objective

Predict computational execution time and, where suitable
hardware measurements exist, energy consumption.

## Training Dataset

HELIOS-BENCH contains locally collected computational
benchmark observations.

## Candidate Models

- Median baseline
- Linear Regression
- Random Forest Regression
- Multilayer Perceptron

## Features

- Worker identity
- CPU model
- Logical CPU cores
- Total RAM
- Workload category
- Computational workload size
- Iteration count
- Thread configuration

## Evaluation

Complete workload configurations are held out for testing.

Candidate models are selected using grouped cross-validation
on the development dataset.

The held-out test dataset is not used for model selection.

The selected model is subsequently refitted for deployment.

## Energy Provenance

Physical energy prediction is trained only on supported
hardware-counter observations.

Constant-power estimates are not treated as measured energy.

## Limitations

- Small initial training dataset.
- Limited hardware diversity.
- Prediction accuracy on unseen hardware is not established.
- Hardware energy-counter access may be unavailable.
- Predictions do not constitute exact physical measurements.
- Input configurations outside observed parameter ranges
  are rejected.
- Background workloads and thermal conditions can affect runtime.
- Cooling, networking and embodied hardware emissions are excluded.

## Intended Use

Experimental workload scheduling and resource allocation.

Not intended for production-grade energy billing or
certified carbon accounting.
