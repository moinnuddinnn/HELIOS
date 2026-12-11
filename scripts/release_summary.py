"""Summarize existing experiments without inventing environmental results."""

import json
from pathlib import Path


def load(name):
    return json.loads((Path("experiments/results") / name).read_text())


def main():
    report = load("dqn_evaluation.json")
    print("SYNTHETIC SIMULATION — held-out scheduling comparison")
    print(
        f"{'Policy':<15}{'Energy (Wh)':>14}{'Carbon (g)':>14}{'Done (%)':>12}{'Response(s)':>14}{'Reward':>12}"
    )
    for row in report["summary"]:
        print(
            f"{row['policy']:<15}{row['mean_energy_kwh'] * 1000:>14.3f}"
            f"{row['mean_emissions_grams']:>14.3f}{row['mean_completion_rate'] * 100:>12.2f}"
            f"{row['mean_response_seconds']:>14.2f}{row['mean_reward']:>12.2f}"
        )
    rows = {row["policy"]: row for row in report["summary"]}
    baseline = rows["balanced"]
    dqn = rows["dqn"]
    print("\nDQN versus balanced:")
    for field in (
        "mean_energy_kwh",
        "mean_emissions_grams",
        "energy_per_completed_job_wh",
    ):
        a, b = baseline[field], dqn[field]
        if a is not None and a > 0 and b is not None:
            print(f"{field}: {(a - b) / a * 100:+.2f}% reduction")
    print(
        f"Completion difference: {(dqn['mean_completion_rate'] - baseline['mean_completion_rate']) * 100:+.2f} percentage points"
    )
    print(
        "Do not claim savings for equivalent work unless completion rates and workloads support that claim."
    )
    prediction = load("prediction.json")
    runtime = prediction["runtime"]
    print("\nLOCAL BENCHMARK MODEL — measured wall-clock runtime")
    print("Selected:", runtime["selected_model"])
    print("Holdout metrics:", runtime["holdout_metrics"])
    print("Energy model:", prediction["energy_status"])
    print("Measured energy observations:", prediction["measured_energy_observations"])
    print("DQN gradient updates:", report["gradient_updates"])


if __name__ == "__main__":
    main()
