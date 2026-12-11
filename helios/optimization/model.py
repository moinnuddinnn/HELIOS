"""Sparse binary MILP with admission priority and conservative reservations."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

BALANCED = (0.25, 0.40, 0.25, 0.10)  # energy, carbon, response, risk


@dataclass(frozen=True)
class Option:
    job: str
    worker: str
    start: int
    end: int  # exclusive reservation slot
    energy: float
    carbon: float
    response: float
    risk: float

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start:
            raise ValueError("Invalid reservation interval")
        if any(not isfinite(v) or v < 0 for v in self.metrics):
            raise ValueError("Invalid scheduling metric")

    @property
    def metrics(self):
        return (self.energy, self.carbon, self.response, self.risk)


@dataclass(frozen=True)
class Plan:
    selected: tuple[Option, ...]
    status: str
    objective: float
    dual_bound: float | None = None
    mip_gap: float | None = None


def normalized_costs(options, weights=BALANCED):
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (4,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Expected four nonnegative finite weights")
    if not options:
        return np.array([], dtype=float)
    matrix = np.array([option.metrics for option in options])
    scale = matrix.max(axis=0)
    scale[scale == 0] = 1
    return (matrix / scale) @ (weights / weights.sum())


def validate_plan(selected, options):
    """Independently check admission, catalog membership and no overlap."""
    catalog = set(options)
    jobs = set()
    occupied = defaultdict(list)
    for option in selected:
        if option not in catalog or option.job in jobs:
            raise ValueError("Unknown option or duplicate job")
        jobs.add(option.job)
        occupied[option.worker].append((option.start, option.end))
    for intervals in occupied.values():
        intervals.sort()
        for left, right in zip(intervals, intervals[1:], strict=False):
            if left[1] > right[0]:
                raise ValueError("Overlapping worker reservations")


def greedy(options, weights=BALANCED, order=None):
    """Earliest available start, then normalized cost, in given job order."""
    costs = normalized_costs(options, weights)
    by_job = defaultdict(list)
    for option, cost in zip(options, costs, strict=True):
        by_job[option.job].append((option, float(cost)))
    selected = []
    busy = defaultdict(list)
    for job in order if order is not None else sorted(by_job):
        candidates = sorted(
            by_job[job],
            key=lambda pair: (pair[0].start, pair[1], pair[0].worker, pair[0].end),
        )
        for option, _ in candidates:
            if all(
                option.end <= start or end <= option.start
                for start, end in busy[option.worker]
            ):
                selected.append(option)
                busy[option.worker].append((option.start, option.end))
                break
    validate_plan(selected, options)
    cost_map = dict(zip(options, costs, strict=True))
    objective = sum(float(cost_map[o]) - (len(by_job) + 1) for o in selected)
    return Plan(tuple(selected), "GREEDY", objective)


def solve(options, weights=BALANCED, time_limit=2.0):
    """Maximize admitted jobs first, then minimize normalized weighted cost.

    HiGHS solves a finite discretized model, not the continuous-time optimum.
    """
    if not isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Time limit must be positive and finite")
    options = tuple(options)
    costs = normalized_costs(options, weights)
    if not options:
        return Plan((), "OPTIMAL_EMPTY", 0.0, 0.0, 0.0)
    if len(set(options)) != len(options):
        raise ValueError("Duplicate catalog options")
    if len(options) > 150_000:
        raise ValueError("Catalog too large; reduce horizon or increase slot size")
    # Each job and each worker-time slot has capacity one.
    rows = {}
    row_indices = []
    columns = []
    for col, option in enumerate(options):
        key = ("job", option.job)
        row_indices.append(rows.setdefault(key, len(rows)))
        columns.append(col)
        for slot in range(option.start, option.end):
            key = ("worker", option.worker, slot)
            row_indices.append(rows.setdefault(key, len(rows)))
            columns.append(col)
    matrix = coo_matrix(
        (np.ones(len(columns)), (row_indices, columns)),
        shape=(len(rows), len(options)),
    ).tocsc()
    n_jobs = len({option.job for option in options})
    # Each selected cost is in [0,1]; admission dominates any cost difference.
    objective = costs - (n_jobs + 1)
    result = milp(
        c=objective,
        integrality=np.ones(len(options), dtype=np.uint8),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, 1),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    status = {
        0: "OPTIMAL",
        1: "TIME_OR_ITERATION_LIMIT",
        2: "INFEASIBLE",
        3: "UNBOUNDED",
        4: "SOLVER_ERROR",
    }.get(result.status, "UNKNOWN")
    fallback = greedy(options, weights)
    if result.x is None:
        return Plan(fallback.selected, f"{status}_GREEDY_FALLBACK", fallback.objective)
    selected = tuple(o for o, x in zip(options, result.x, strict=True) if x > 0.5)
    validate_plan(selected, options)
    value = float(sum(c for c, x in zip(objective, result.x, strict=True) if x > 0.5))
    if fallback.objective < value - 1e-7:
        return Plan(fallback.selected, f"{status}_GREEDY_INCUMBENT", fallback.objective)
    bound = getattr(result, "mip_dual_bound", None)
    gap = getattr(result, "mip_gap", None)
    return Plan(
        selected,
        status,
        value,
        float(bound) if bound is not None and isfinite(bound) else None,
        float(gap) if gap is not None and isfinite(gap) else None,
    )


def metrics(selected, submitted):
    if submitted < 1:
        raise ValueError("Submitted count must be positive")
    return {
        "submitted": submitted,
        "completed": len(selected),
        "completion_rate": len(selected) / submitted,
        "energy_kwh": sum(o.energy for o in selected),
        "emissions_grams": sum(o.carbon for o in selected),
        "total_response_seconds": sum(o.response for o in selected),
        "mean_response_seconds": (
            sum(o.response for o in selected) / len(selected) if selected else None
        ),
        "sum_failure_risk": sum(o.risk for o in selected),
    }


def nondominated(rows):
    """Filter sampled solutions: maximize completion, then Pareto objectives."""
    if not rows:
        return []
    best_count = max(row["completed"] for row in rows)
    keys = (
        "energy_kwh",
        "emissions_grams",
        "total_response_seconds",
        "sum_failure_risk",
    )
    candidates = [row for row in rows if row["completed"] == best_count]
    return [
        row
        for row in candidates
        if not any(
            all(other[k] <= row[k] + 1e-10 for k in keys)
            and any(other[k] < row[k] - 1e-10 for k in keys)
            for other in candidates
        )
    ]
