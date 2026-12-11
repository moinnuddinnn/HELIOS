# HELIOS-BENCH

HELIOS-BENCH is an original computational benchmarking
dataset for energy-aware AI workload scheduling.

## Workloads

- NumPy matrix multiplication
- Multilayer perceptron training
- Random Forest training

## Experimental parameters

- Workload size
- Iteration count
- Computational thread configuration
- Hardware characteristics
- Reproducible random seeds

## Measurements

- Wall-clock runtime
- Process CPU time
- Process memory snapshots
- CPU utilization before execution
- CPU-package energy, where available
- Estimated energy, where explicitly configured

## Energy provenance

INTEL_RAPL_PACKAGE:
Hardware-reported energy within a single CPU-package domain.

ESTIMATED_CONSTANT_POWER:
Energy calculated from runtime and an assumed power value.

UNAVAILABLE:
No energy reading or estimate was available.

## Limitations

- CPU-package energy is not whole-device electricity usage.
- Package readings can include unrelated background activity.
- Estimated energy is not independently measured energy.
- Memory measurements are snapshots rather than peak usage.
- The initial dataset represents a limited number of physical devices.
- Benchmark order is randomized, but thermal and warm-up effects
  may still influence execution time.
- Cooling, network and embodied hardware emissions are excluded.

## Research objective

Train and evaluate machine-learning models that predict
computational runtime and, where appropriate energy labels
are available, workload energy requirements.
