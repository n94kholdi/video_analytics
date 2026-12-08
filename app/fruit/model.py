"""Domain model for the fruit sampler (S5).

The database remains the source of truth: ``FruitCameraProfile`` holds the
pallet config and ``FruitSamplingRun`` holds one sampling attempt. This module
only describes those rows to the scheduler and the worker, so no new Prisma
column is required.

Two stages are always distinct:

- ``count``: SAM on the pallet ROI, produces fruit count and size statistics.
- ``quality``: VLM on the processed pallet image, produces a freshness verdict.

Traceability lives in ``fruit_run_stage`` (one row per stage). Artifact storage
keeps exactly one processed image per stage. A skipped frame has no image and
therefore can never be persisted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class FruitStage(str, Enum):
    COUNT = "count"
    QUALITY = "quality"

    @property
    def queue(self) -> str:
        return "q.sam.fruit" if self is FruitStage.COUNT else "q.vlm.fruit"


class RunTrigger(str, Enum):
    SCHEDULED = "SCHEDULED"
    MANUAL = "MANUAL"


class RunStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StageStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class FruitProfile:
    """Projection of one enabled ``FruitCameraProfile`` row plus its camera."""

    camera_id: str
    stream_url: str
    pallet_type: str
    corners: tuple[tuple[float, float], ...]
    count_interval_minutes: int = 30
    quality_interval_minutes: int = 60
    quality_enabled: bool = True
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id is required")
        if self.count_interval_minutes < 1:
            raise ValueError("count_interval_minutes must be >= 1")
        if self.quality_interval_minutes < 1:
            raise ValueError("quality_interval_minutes must be >= 1")
        if len(self.corners) != 4:
            raise ValueError("corners must contain exactly 4 normalized points")

    @property
    def count_interval_seconds(self) -> float:
        return float(self.count_interval_minutes) * 60.0


@dataclass(frozen=True, slots=True)
class FruitRun:
    """One sampling attempt, scheduled or manual."""

    run_id: str
    camera_id: str
    trigger: RunTrigger
    status: RunStatus
    scheduled_for: float
    started_at: float | None
    count_interval_minutes: int
    quality_interval_minutes: int
    quality_requested: bool


@dataclass(frozen=True, slots=True)
class ClaimedRun:
    """A claimed run plus the profile config the worker needs."""

    run: FruitRun
    profile: FruitProfile


@dataclass(frozen=True, slots=True)
class StagePrediction:
    """What a stage produced. ``image`` is the processed frame, never a raw one."""

    payload: Mapping[str, Any]
    image: bytes | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.payload)


@dataclass(frozen=True, slots=True)
class ProcessedArtifact:
    """The only artifact policy allowed: one processed image plus prediction."""

    run_id: str
    stage: FruitStage
    image: bytes
    prediction: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class StageRecord:
    run_id: str
    stage: FruitStage
    status: StageStatus
    attempt: int
    started_at: float
    heartbeat_at: float
    finished_at: float | None = None
    prediction: Mapping[str, Any] | None = None
    artifact_ref: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class FruitRunOutcome:
    """Final fact handed to the platform API so Prisma rows stay its own."""

    run_id: str
    camera_id: str
    status: RunStatus
    started_at: float
    finished_at: float
    count: Mapping[str, Any] | None = None
    quality: Mapping[str, Any] | None = None
    count_artifact_ref: str | None = None
    quality_artifact_ref: str | None = None
    error: str | None = None

    @property
    def fruit_count(self) -> int | None:
        if self.count is None:
            return None
        value = self.count.get("fruit_count")
        return int(value) if isinstance(value, (int, float)) else None


@dataclass(slots=True)
class FruitMetrics:
    """Bounded counters for the cadence report and ``/metrics``."""

    due: int = 0
    claimed: int = 0
    started: int = 0
    completed: int = 0
    failed: int = 0
    timed_out: int = 0
    dropped: int = 0
    duplicate: int = 0
    manual_claimed: int = 0
    manual_rejected: int = 0
    artifacts_saved: int = 0
    skipped_frames: int = 0
    stale_recovered: int = 0
    stages: dict[str, int] = field(default_factory=dict)

    def count_stage(self, stage: FruitStage, status: str) -> None:
        key = f"{stage.value}.{status}"
        self.stages[key] = self.stages.get(key, 0) + 1

    def snapshot(self) -> Mapping[str, object]:
        return {
            "due": self.due,
            "claimed": self.claimed,
            "started": self.started,
            "completed": self.completed,
            "failed": self.failed,
            "timedOut": self.timed_out,
            "dropped": self.dropped,
            "duplicate": self.duplicate,
            "manualClaimed": self.manual_claimed,
            "manualRejected": self.manual_rejected,
            "artifactsSaved": self.artifacts_saved,
            "skippedFrames": self.skipped_frames,
            "staleRecovered": self.stale_recovered,
            "stages": dict(self.stages),
        }
