# HELIOS-RL

## Objective

Learn an energy-aware computational scheduling policy for
heterogeneous distributed computing environments.

## Algorithm

Deep Q-Network (DQN).

## Environment

Custom Gymnasium environment using the HELIOS discrete-event
simulation engine.

## Observation Space

For 30 computational workers:

- 9 global workload and scheduling features.
- 8 features per computational worker.
- 249 total input features.

## Action Space

- 30 worker-selection actions.
- 1 deferral action.

Hardware-incompatible and deadline-infeasible assignments
are masked during action selection and target computation.

## Neural Architecture

249 -> 128 -> 64 -> 31

42,271 trainable parameters in the default configuration.

## Training Mechanisms

- Experience replay
- Target neural network
- Epsilon-greedy exploration
- Adam optimizer
- Huber loss
- Gradient clipping
- CPU-compatible training

## Evaluation

The learned scheduling policy is compared against:

- Random
- Round Robin
- Fastest Worker
- Minimum Energy
- Minimum Carbon
- Balanced multi-objective scheduling

Training and evaluation scenarios use disjoint random seeds.

## Limitations

- Training and evaluation use synthetic computational workloads.
- Energy consumption and emissions are simulated estimates.
- Carbon profiles are synthetic.
- The initial model supports a fixed worker count.
- Deferral occurs until subsequent simulation events.
- The reward coefficients are experimental assumptions.
- Discounting occurs per decision, not per elapsed second.
- No real-world environmental savings have been established.
- The learned model may not outperform simpler scheduling policies.
- The supervised physical-hardware predictor is a separate subsystem.
- Real distributed workload execution remains a future integration step.
