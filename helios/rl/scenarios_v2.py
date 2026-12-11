"""Controlled scenario generation using existing simulator contracts."""

import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from helios.data.importers import sha256_file
from helios.rl.environment import SchedulingEnv
from helios.scheduler.policies import Policy, Scheduler
from helios.simulator.engine import decision_stream
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def load_trace(path):
    path = Path(path)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    checksum = sha256_file(path)
    if checksum != manifest["output_sha256"]:
        raise ValueError("Trace checksum mismatch")
    with path.open(newline="", encoding="utf-8") as source:
        arrivals = np.array(
            [float(row["arrival_seconds"]) for row in csv.DictReader(source)]
        )
    if not np.isfinite(arrivals).all() or np.any(np.diff(arrivals) < 0):
        raise ValueError("Invalid trace arrival order")
    return arrivals, checksum


def scenario(workers, jobs, seed, mean_gap=20.0, trace=None):
    if mean_gap <= 0 or jobs < 1:
        raise ValueError("Invalid scenario size or gap")
    machines = generate_workers(count=workers, seed=seed)
    workloads = generate_workloads(count=jobs, seed=seed)
    if trace is None:
        arrivals = [job.arrival_seconds * mean_gap / 20 for job in workloads]
    else:
        if len(trace) != jobs or jobs < 2 or trace[-1] <= trace[0]:
            raise ValueError("Trace window needs positive span and matching length")
        arrivals = (trace - trace[0]) * (mean_gap * (jobs - 1) / (trace[-1] - trace[0]))
    workloads = [
        job.model_copy(
            update={
                "arrival_seconds": float(arrival),
                "deadline_seconds": float(arrival) + job.time_budget_seconds,
            }
        )
        for job, arrival in zip(workloads, arrivals, strict=True)
    ]
    return machines, workloads


class ScenarioEnv(SchedulingEnv):
    """Reuse the original observation and reward contract for explicit scenarios."""

    def reset_scenario(self, workers, workloads, seed):
        gym.Env.reset(self, seed=seed)
        if len(workers) != self.worker_count:
            raise ValueError("Worker count differs from environment")
        self.close()
        self.workers = workers
        self.stream = decision_stream(
            workers,
            workloads,
            policy="dqn_v2",
            seed=seed,
            simulate_failures=self.simulate_failures,
        )
        self.current = None
        self.result = None
        self.previous_score = 0.0
        self.done = False
        self._advance(initial=True)
        return self._observation(), self._info()

    def expert_action(self):
        if self.current is None:
            return self.defer_action
        decision = self.current
        estimate = Scheduler(Policy.BALANCED).select(
            list(decision.available), decision.workload, decision.now
        )
        if estimate is None:
            return self.defer_action
        return next(
            i
            for i, worker in enumerate(self.workers)
            if worker.worker_id == estimate.worker_id
        )
