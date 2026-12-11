"""Shared scheduling objective for reinforcement-learning evaluation."""

from helios.simulator.engine import Attempt, JobResult


def scheduling_score(
    attempts: tuple[Attempt, ...],
    jobs: tuple[JobResult, ...],
) -> float:
    """Calculate the cumulative experimental scheduling reward."""

    score = 0.0

    for attempt in attempts:
        energy_wh = attempt.estimate.energy_kwh * 1000
        emissions = attempt.estimate.emissions_grams

        score -= 0.25 * energy_wh / 2
        score -= 0.40 * emissions

        if not attempt.succeeded:
            score -= 0.15

    for job in jobs:
        if job.status == "completed":
            response = job.finished_seconds - job.arrival_seconds

            budget = job.deadline_seconds - job.arrival_seconds

            score += 2.0
            score -= 0.25 * response / budget

        else:
            score -= 3.0

    return float(score)
