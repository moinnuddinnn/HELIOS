"""Integration checks for explicit scheduling scenarios."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from helios.rl.scenarios_v2 import ScenarioEnv, scenario
from helios.scheduler.policies import Policy
from helios.simulator.engine import run_simulation


def test_trace_scaling_preserves_deadline_budget():
    _, normal = scenario(5, 4, 42)
    _, traced = scenario(5, 4, 42, 5.0, np.array([0.0, 0.0, 2.0, 10.0]))
    assert traced[-1].arrival_seconds == pytest.approx(15.0)
    assert traced[0].arrival_seconds == traced[1].arrival_seconds
    for a, b in zip(normal, traced, strict=True):
        assert a.time_budget_seconds == pytest.approx(b.time_budget_seconds)


def test_expert_matches_balanced_simulation():
    workers, jobs = scenario(8, 20, 42, 5.0)
    expected = run_simulation(
        workers, jobs, policy=Policy.BALANCED, seed=42, simulate_failures=True
    )
    env = ScenarioEnv(worker_count=8, job_count=20, simulate_failures=True)
    _, info = env.reset_scenario(workers, jobs, 42)
    done = False
    while not done:
        action = env.expert_action()
        assert info["action_mask"][action]
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert env.result.jobs == expected.jobs
    assert env.result.attempts == expected.attempts
    env.close()
