"""Computational workload definitions for HELIOS."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WorkloadType(str, Enum):
    """Supported computational workload categories."""

    MATRIX_MULTIPLICATION = "matrix_multiplication"
    NEURAL_NETWORK_TRAINING = "neural_network_training"
    RANDOM_FOREST_TRAINING = "random_forest_training"
    IMAGE_INFERENCE = "image_inference"
    HYPERPARAMETER_SEARCH = "hyperparameter_search"


class Accelerator(str, Enum):
    """Required computational accelerator."""

    CPU = "cpu"
    GPU = "gpu"


class Workload(BaseModel):
    """Validated computational task specification."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    workload_id: str = Field(min_length=1)
    name: str = Field(min_length=1)

    workload_type: WorkloadType

    work_units: float = Field(gt=0)

    required_cpu_cores: int = Field(default=1, ge=1)
    required_ram_mb: int = Field(ge=1)

    accelerator: Accelerator = Accelerator.CPU
    required_gpu_memory_mb: int = Field(default=0, ge=0)

    arrival_seconds: float = Field(default=0, ge=0)
    deadline_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_constraints(self) -> "Workload":
        """Validate relationships between workload requirements."""

        if self.deadline_seconds <= self.arrival_seconds:
            raise ValueError("Deadline must be after arrival")

        if self.accelerator == Accelerator.GPU and self.required_gpu_memory_mb <= 0:
            raise ValueError("GPU workloads require GPU memory")

        if self.accelerator == Accelerator.CPU and self.required_gpu_memory_mb > 0:
            raise ValueError("CPU workloads cannot require GPU memory")

        return self

    @property
    def time_budget_seconds(self) -> float:
        """Available time between arrival and deadline."""
        return self.deadline_seconds - self.arrival_seconds
