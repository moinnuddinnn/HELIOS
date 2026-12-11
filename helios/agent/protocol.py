"""Validated task specifications and execution report signatures."""

import hashlib
import json
from typing import Literal

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Spec(BaseModel):
    """Allowlisted CPU workloads, never arbitrary executable code."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["matrix_multiply", "train_mlp", "train_random_forest"]
    size: int = Field(ge=1, le=2048)
    iterations: int = Field(ge=1, le=100)
    threads: int = Field(default=1, ge=1, le=4)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    deadline_seconds: int = Field(default=120, ge=10, le=600)
    mode: Literal["fastest", "energy", "carbon"] = "fastest"

    @model_validator(mode="after")
    def check_limits(self):
        if self.kind == "train_mlp" and (self.size > 128 or self.iterations > 50):
            raise ValueError("MLP exceeds supported limits")
        if self.kind == "train_random_forest" and (
            self.size > 200 or self.iterations != 1
        ):
            raise ValueError("Invalid forest configuration")
        return self


class Registration(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    public_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    cpu_model: str = Field(min_length=1, max_length=250)
    logical_cores: int = Field(ge=1)
    total_ram_mb: float = Field(gt=0)
    available_ram_mb: float = Field(ge=0)
    assumed_power_watts: float | None = Field(default=None, gt=0)
    carbon_intensity: float | None = Field(default=None, ge=0)


class Heartbeat(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    available_ram_mb: float = Field(ge=0)
    task_id: str | None = None
    attempt_id: str | None = None


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    attempt_id: str
    report: dict
    signature: str = Field(pattern=r"^[0-9a-f]{128}$")


class Failure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    attempt_id: str
    reason: str = Field(min_length=1, max_length=300)


def canonical(value: dict) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value: dict) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def verify_report(public_key: str, report: dict, signature: str) -> None:
    """Raise if the Ed25519 signature does not match the report."""
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key)).verify(
        bytes.fromhex(signature), canonical(report)
    )
