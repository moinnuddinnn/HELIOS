"""Gymnasium environment for energy-aware computational scheduling."""

import math
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from helios.core.workload import Accelerator
from helios.rl.rewards import scheduling_score
from helios.simulator.engine import decision_stream
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


class SchedulingEnv(gym.Env):
    """Interactive distributed computational scheduling environment."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        worker_count=30,
        job_count=100,
        simulate_failures=True,
    ):
        super().__init__()

        if worker_count < 1 or job_count < 1:
            raise ValueError("Workers and jobs must be positive")

        self.worker_count = worker_count
        self.job_count = job_count
        self.simulate_failures = simulate_failures

        self.defer_action = worker_count

        self.action_space = spaces.Discrete(worker_count + 1)

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(9 + 8 * worker_count,),
            dtype=np.float32,
        )

        self.workers = []
        self.current = None
        self.result = None
        self.stream = None
        self.done = True
        self.previous_score = 0.0

    def reset(self, *, seed=None, options=None):
        """Initialize a reproducible computational scenario."""

        super().reset(seed=seed)

        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))

        self.workers = generate_workers(
            count=self.worker_count,
            seed=seed,
        )

        workloads = generate_workloads(
            count=self.job_count,
            seed=seed,
        )

        self.stream = decision_stream(
            self.workers,
            workloads,
            policy="dqn",
            seed=seed,
            simulate_failures=self.simulate_failures,
        )

        self.current = None
        self.result = None
        self.previous_score = 0.0
        self.done = False

        self._advance(initial=True)

        return self._observation(), self._info()

    def _advance(self, action=None, initial=False):
        """Advance the simulator to its next decision."""

        try:
            self.current = next(self.stream) if initial else self.stream.send(action)

        except StopIteration as finished:
            self.current = None
            self.result = finished.value

    def action_mask(self):
        """Identify hardware- and deadline-compatible actions."""

        mask = np.zeros(
            self.action_space.n,
            dtype=bool,
        )

        mask[self.defer_action] = True

        if self.current is not None:
            candidate_ids = {item.worker_id for item in self.current.candidates}

            for index, worker in enumerate(self.workers):
                mask[index] = worker.worker_id in candidate_ids

        return mask

    def _observation(self):
        """Convert the current scheduling decision to a feature vector."""

        if self.current is None:
            return np.zeros(
                self.observation_space.shape,
                dtype=np.float32,
            )

        decision = self.current
        workload = decision.workload

        phase = 2 * math.pi * decision.now / 86400

        remaining = max(
            0.0,
            workload.deadline_seconds - decision.now,
        )

        features = [
            math.sin(phase),
            math.cos(phase),
            workload.work_units / 30000,
            remaining / 900,
            decision.queue_size / 30,
            float(workload.accelerator == Accelerator.GPU),
            workload.required_cpu_cores / 32,
            workload.required_ram_mb / 65536,
            workload.required_gpu_memory_mb / 16384,
        ]

        candidates = {item.worker_id: item for item in decision.candidates}

        for worker in self.workers:
            estimate = candidates.get(worker.worker_id)

            busy = decision.busy_remaining.get(
                worker.worker_id,
                0.0,
            )

            features.extend(
                [
                    float(estimate is not None),
                    busy / 900,
                    (estimate.runtime_seconds / 900 if estimate else 0.0),
                    (estimate.energy_kwh * 1000 / 10 if estimate else 0.0),
                    (estimate.emissions_grams / 5 if estimate else 0.0),
                    1.0 - worker.reliability,
                    worker.cpu_speed / 1000,
                    worker.gpu_speed / 3000,
                ]
            )

        return np.clip(
            np.asarray(features, dtype=np.float32),
            -1.0,
            1.0,
        )

    def _info(self):
        """Return action masks and final metrics."""

        info = {
            "action_mask": self.action_mask(),
        }

        if self.result is not None:
            info["metrics"] = self.result.metrics()

        return info

    def _score(self):
        """Calculate cumulative reward at the current decision."""

        if self.result is not None:
            return scheduling_score(
                self.result.attempts,
                self.result.jobs,
            )

        return scheduling_score(
            self.current.attempts,
            self.current.finished,
        )

    def step(self, action):
        """Execute a valid scheduling action."""

        if self.done:
            raise RuntimeError("Reset the environment first")

        if not self.action_space.contains(action):
            raise ValueError("Action is outside action space")

        if not self.action_mask()[action]:
            raise ValueError("Action is masked")

        if self.current is not None:
            worker_id = (
                None if action == self.defer_action else self.workers[action].worker_id
            )

            self._advance(worker_id)

        score = self._score()
        reward = score - self.previous_score
        self.previous_score = score

        terminated = self.result is not None

        self.done = terminated

        return (
            self._observation(),
            float(reward),
            terminated,
            False,
            self._info(),
        )

    def close(self):
        if self.stream is not None:
            self.stream.close()

        self.done = True
