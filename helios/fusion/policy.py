"""Use only comparable, in-domain benchmark predictions for dispatch."""

import math
import threading

from helios.agent.store import Queue
from helios.prediction.v2 import predict


class PredictionPolicy:
    def __init__(self, bundle):
        if bundle["schema_version"] != 2:
            raise ValueError("Expected a v2 prediction bundle")
        self.bundle = bundle
        self.lock = threading.Lock()

    def assess(self, profile, spec):
        expected = self.bundle["profile"]
        for key in ("worker_id", "cpu_model", "logical_cores", "total_ram_mb"):
            if profile.get(key) != expected[key]:
                return {"supported": False, "reason": f"Unsupported {key}"}
        if spec.get("seed", 42) != 42:
            return {"supported": False, "reason": "Benchmark seed differs"}
        try:
            with self.lock:
                result = predict(
                    self.bundle,
                    profile["worker_id"],
                    spec["kind"],
                    spec["size"],
                    spec["iterations"],
                    spec["threads"],
                )
            low, point, upper = (
                float(result[key])
                for key in ("lower_seconds", "runtime_seconds", "upper_seconds")
            )
            if not all(math.isfinite(x) for x in (low, point, upper)):
                raise ValueError("Nonfinite prediction")
            if not 0 < low <= point <= upper:
                raise ValueError("Invalid prediction interval")
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            return {"supported": False, "reason": str(exc)}
        power = profile.get("assumed_power_watts")
        carbon = profile.get("carbon_intensity")
        energy = None if power is None else upper * power
        emissions = (
            None if energy is None or carbon is None else energy / 3.6e6 * carbon
        )
        scores = {"fastest": upper, "energy": energy, "carbon": emissions}
        score = scores[spec["mode"]]
        if score is not None and (not math.isfinite(score) or score < 0):
            score = None
        return {
            "supported": True,
            "prediction": result,
            "score": score,
            "score_basis": "UPPER_EMPIRICAL_WARMED_RUNTIME",
            "estimated_upper_energy_joules": energy,
            "estimated_upper_emissions_grams": emissions,
            "energy_origin": "ASSUMED_POWER_AND_CARBON_NOT_MEASURED",
            "assumed_power_watts": power,
            "assumed_carbon_intensity": carbon,
            "reason": "Comparable score"
            if score is not None
            else "Missing assumptions",
        }

    def select(self, candidates, spec):
        if not candidates:
            raise ValueError("No candidate workers")
        rows = [self.assess(profile, spec) for _, profile in candidates]
        if not all(row["supported"] and row["score"] is not None for row in rows):
            return candidates[0][0], "fair_available_fallback_v2"
        if len(candidates) == 1:
            return candidates[0][0], "v2_supported_single_candidate"
        index = min(range(len(rows)), key=lambda i: rows[i]["score"])
        return candidates[index][0], "v2_upper_" + spec["mode"]


class FusionQueue(Queue):
    def __init__(self, path, policy, **kwargs):
        super().__init__(path, **kwargs)
        self.policy = policy

    def _select(self, candidates, spec):
        return self.policy.select(candidates, spec)
