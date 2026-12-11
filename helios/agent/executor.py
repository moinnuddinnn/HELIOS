"""Child process executing one validated, bounded benchmark."""

import json
import sys

from helios.agent.protocol import Spec
from helios.benchmark.runner import run_benchmark


def main():
    payload = json.load(sys.stdin)
    spec = Spec.model_validate(payload["spec"])
    result = run_benchmark(
        spec.kind,
        spec.size,
        spec.iterations,
        threads=spec.threads,
        seed=spec.seed,
        worker_id=payload["worker_id"],
        assumed_power_watts=payload.get("assumed_power_watts"),
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
