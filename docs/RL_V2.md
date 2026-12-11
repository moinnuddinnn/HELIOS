# HELIOS-RL v2

The v2 agent reuses the existing 9 job features and 8 features per worker from
`SchedulingEnv`. A shared encoder and mean pooling yield permutation-equivariant
worker scores and an invariant defer action. Dueling advantages are centered over
valid actions. Double DQN uses online action selection and target evaluation;
terminal transitions have no bootstrap. Proportional prioritized replay samples
with replacement and applies minibatch-normalized importance weights. Training
begins with Balanced-policy demonstrations, then uses masked epsilon-greedy
learning with a decaying imitation auxiliary loss. The original reward is unchanged.

## Run

```bash
python scripts/train_dqn_v2.py --workers 8 --jobs 20 --episodes 3 --demo-episodes 2 --eval-jobs 20 --eval-seeds 3141 --no-legacy --no-trace --model runtime/dqn_v2_pilot.pt --output runtime/dqn_v2_pilot.json
python scripts/train_dqn_v2.py
```

Default: 20 demonstration episodes, 120 RL episodes, 100 jobs per episode, 30
workers, one training seed sequence beginning at 2026, five evaluation seeds
3141–3145. Curriculum uses exponential arrivals with expected gaps 20, 10 and 5
seconds. Evaluation compares six conventional policies and both DQNs on identical
worker/workload/failure scenarios: normal, congested and trace-derived arrival
patterns (five disjoint windows of 200 rows). Trace input is verified against the
STEP 17 manifest. Only relative arrival times are trace-derived, rescaled to a
5-second average gap; all hardware, workload demands, regional intensity and
failure parameters remain synthetic. The trace is not used in training. The
historical CEA constant factor from STEP 17 is not applied here; existing synthetic
regional carbon profiles are used for all policies.

`--no-trace` and `--no-legacy` explicitly disable these evaluation components;
use only for pilot or clearly labeled partial comparisons. Existing DQN checkpoint
must be local/trusted and load with `weights_only=True`. The final v2 model is
saved separately. This is not an operational worker scheduling policy.

The legacy DQN has a different training budget, so comparisons do not isolate any
one architectural change. One training seed is insufficient to establish robust
superiority. Evaluate all metrics and report negative results; do not tune on these
held-out seeds. The reward is cumulative and includes simulated completion,
energy, carbon, retry and latency terms. Response times refer to completed jobs.
