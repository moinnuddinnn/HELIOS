"""Demonstrate the HELIOS synthetic computational network."""

from helios.scheduler.constraints import eligible_workers
from helios.simulator.estimator import estimate_execution
from helios.simulator.workers import generate_workers
from helios.simulator.workloads import generate_workloads


def main():
    workers = generate_workers(count=30, seed=42)
    workloads = generate_workloads(count=100, seed=42)

    print("=" * 75)
    print("HELIOS-SIM | COMPUTATIONAL NETWORK")
    print("=" * 75)

    print(f"Registered workers: {len(workers)}")
    print(f"GPU-enabled workers: {sum(w.has_gpu for w in workers)}")
    print(f"Generated workloads: {len(workloads)}")

    print("\nCOMPUTATIONAL ASSIGNMENT ANALYSIS")
    print("-" * 75)

    for workload in workloads[:10]:
        candidates = eligible_workers(workers, workload)

        estimates = [estimate_execution(worker, workload) for worker in candidates]

        feasible = [estimate for estimate in estimates if estimate.meets_deadline]

        print(f"\n{workload.workload_id}: {workload.name}")
        print(f"  Eligible workers: {len(candidates)}")
        print(f"  Deadline-feasible: {len(feasible)}")

        if not feasible:
            print("  No deadline-feasible assignment")
            continue

        fastest = min(
            feasible,
            key=lambda item: item.runtime_seconds,
        )

        greenest = min(
            feasible,
            key=lambda item: item.emissions_grams,
        )

        efficient = min(
            feasible,
            key=lambda item: item.energy_kwh,
        )

        print(f"  Fastest: {fastest.worker_id} | {fastest.runtime_seconds:.2f} s")

        print(
            f"  Most energy-efficient: {efficient.worker_id}"
            f" | {efficient.energy_kwh * 1000:.4f} Wh"
        )

        print(
            f"  Lowest emissions: {greenest.worker_id}"
            f" | {greenest.emissions_grams:.4f} gCO2"
        )

    print("\n" + "=" * 75)
    print("HELIOS-SIM COMPARISON COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()
