"""Independent checks of the finite scheduling optimization model."""

from itertools import combinations

import pytest

from helios.optimization.model import (
    Option,
    greedy,
    metrics,
    nondominated,
    normalized_costs,
    solve,
    validate_plan,
)


def opt(job, worker, start=0, end=1, energy=1):
    return Option(job, worker, start, end, energy, energy, end, 0.01)


def test_global_beats_greedy():
    options = [
        opt("a", "w1"),
        opt("a", "w2", energy=2),
        opt("b", "w1", energy=2),
        opt("b", "w2", energy=100),
    ]
    greedy_plan = greedy(options, (1, 0, 0, 0))
    plan = solve(options, (1, 0, 0, 0))
    assert plan.status == "OPTIMAL"
    assert sum(o.energy for o in greedy_plan.selected) == 101
    assert sum(o.energy for o in plan.selected) == 4


def test_admission_dominates_cost():
    options = [opt("a", "w1"), opt("a", "w2", energy=1000), opt("b", "w1")]
    plan = solve(options, (1, 0, 0, 0))
    assert len(plan.selected) == 2


def test_overlap_excluded_and_touching_allowed():
    options = [opt("a", "w1", 0, 2), opt("b", "w1", 1, 3), opt("c", "w1", 2, 4)]
    plan = solve(options)
    assert {o.job for o in plan.selected} == {"a", "c"}
    with pytest.raises(ValueError, match="Overlapping"):
        validate_plan(options[:2], options)


def test_duplicate_job_rejected():
    options = [opt("a", "w1"), opt("a", "w2")]
    assert len(solve(options).selected) == 1
    with pytest.raises(ValueError, match="duplicate job"):
        validate_plan(options, options)


def test_empty_catalog():
    assert solve([]).status == "OPTIMAL_EMPTY"
    assert metrics([], 2)["mean_response_seconds"] is None


def test_invalid_input():
    with pytest.raises(ValueError):
        opt("a", "w", 2, 1)
    with pytest.raises(ValueError):
        solve([opt("a", "w")], (-1, 0, 1, 0))
    with pytest.raises(ValueError):
        solve([opt("a", "w")], time_limit=0)


def test_matches_exhaustive_enumeration():
    options = [
        opt("a", "w1", 0, 2, 4),
        opt("a", "w2", 0, 1, 3),
        opt("b", "w1", 1, 2, 1),
        opt("b", "w2", 1, 2, 2),
        opt("c", "w1", 2, 3, 4),
    ]
    costs = dict(zip(options, normalized_costs(options), strict=True))
    objectives = []
    for count in range(len(options) + 1):
        for subset in combinations(options, count):
            try:
                validate_plan(subset, options)
            except ValueError:
                continue
            objectives.append(sum(costs[o] - 4 for o in subset))
    assert solve(options).objective == pytest.approx(min(objectives))


def test_pareto_filters_lower_admission_and_dominated():
    a = {**metrics([opt("a", "w", energy=1)], 2), "name": "a"}
    b = {**metrics([opt("a", "w", energy=2)], 2), "name": "b"}
    c = {**metrics([], 2), "name": "c"}
    assert [row["name"] for row in nondominated([a, b, c])] == ["a"]


def test_timeout_returns_feasible_plan():
    options = [
        opt(str(job), str(worker), start, start + 2, energy=worker + 1)
        for job in range(10)
        for worker in range(4)
        for start in range(10)
    ]
    plan = solve(options, time_limit=0.001)
    validate_plan(plan.selected, options)
    assert plan.status
