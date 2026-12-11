import numpy as np
import pytest

pytest.importorskip("gymnasium")

from helios.rl.environment import SchedulingEnv
from helios.rl.rewards import scheduling_score


def test_environment_dimensions():
    env = SchedulingEnv(worker_count=30, job_count=10)
    observation, info = env.reset(seed=42)

    assert observation.shape == (249,)
    assert env.observation_space.contains(observation)
    assert info["action_mask"].shape == (31,)
    assert info["action_mask"][-1]

    env.close()


def test_environment_reproducibility():
    first = SchedulingEnv(job_count=10)
    second = SchedulingEnv(job_count=10)

    a, info_a = first.reset(seed=42)
    b, info_b = second.reset(seed=42)

    assert np.array_equal(a, b)
    assert np.array_equal(
        info_a["action_mask"],
        info_b["action_mask"],
    )

    first.close()
    second.close()


def test_invalid_action():
    env = SchedulingEnv(job_count=10)
    env.reset(seed=42)

    with pytest.raises(ValueError):
        env.step(999)

    env.close()


def test_complete_episode():
    env = SchedulingEnv(job_count=20)
    _, info = env.reset(seed=42)

    total_reward = 0.0
    terminated = False

    while not terminated:
        valid = np.flatnonzero(info["action_mask"])
        action = int(valid[0])

        _, reward, terminated, _, info = env.step(action)
        total_reward += reward

    assert info["metrics"]["submitted"] == 20
    assert env.result is not None

    assert total_reward == pytest.approx(
        scheduling_score(
            env.result.attempts,
            env.result.jobs,
        )
    )

    env.close()


def test_all_deferred_jobs_receive_penalty():
    env = SchedulingEnv(job_count=10)

    env.reset(seed=42)

    total = 0.0
    terminated = False

    while not terminated:
        _, reward, terminated, _, info = env.step(env.defer_action)

        total += reward

    assert info["metrics"]["completed"] == 0
    assert info["metrics"]["expired"] == 10
    assert total == pytest.approx(-30.0)

    env.close()
