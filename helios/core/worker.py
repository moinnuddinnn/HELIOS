"""Computational worker models for the HELIOS network."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class WorkerStatus(str, Enum):
    """Operational status of a computational worker."""

    AVAILABLE = "available"
    BUSY = "busy"
    OFFLINE = "offline"
    MAINTENANCE = "maintenance"


class Worker(BaseModel):
    """Validated snapshot of a computational worker."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
    )

    worker_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    region: str = Field(min_length=1)

    cpu_cores: int = Field(ge=0)
    available_ram_mb: int = Field(ge=0)

    cpu_speed: float = Field(gt=0)
    gpu_speed: float = Field(default=0, ge=0)
    available_gpu_memory_mb: int = Field(default=0, ge=0)

    estimated_power_watts: float = Field(gt=0)
    carbon_intensity: float = Field(ge=0)
    reliability: float = Field(default=0.99, ge=0, le=1)

    status: WorkerStatus = WorkerStatus.AVAILABLE

    @property
    def has_gpu(self) -> bool:
        """Determine whether usable GPU resources exist."""
        return (
            self.gpu_speed > 0
            and self.available_gpu_memory_mb > 0
        )

    @property
    def is_available(self) -> bool:
        """Determine whether the worker accepts new jobs."""
        return self.status == WorkerStatus.AVAILABLE
