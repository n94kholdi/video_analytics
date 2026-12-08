"""Fruit sampling in the backend (S5).

Public surface:

- ``FruitSettings``: env-driven cadence and capacity limits.
- ``FruitCadence``: 5/30/60-minute slots with per-camera phase and jitter.
- ``SqlFruitSource`` / ``InMemoryFruitSource``: claim of profiles and manual runs.
- ``FruitRunExecutor``: one stage with bounded attempts and a processed frame.
- ``FruitDispatcher``: claim, admit, enqueue, consume, finish.
- ``FruitRuntime`` / ``build_fruit_runtime``: process assembly behind a flag.

Nothing here runs inside Next.js. The flag is
``VIDEO_ANALYTICS_FRUIT_SCHEDULER_ENABLED`` and it defaults to false.
"""

from app.fruit.cadence import FruitCadence
from app.fruit.dispatcher import (
    COUNT_QUEUE,
    QUALITY_QUEUE,
    FruitDispatcher,
    FruitRuntime,
    SweepReport,
    attach_to_scheduler,
    build_fruit_runtime,
    build_stage_envelope,
)
from app.fruit.model import (
    ClaimedRun,
    FruitMetrics,
    FruitProfile,
    FruitRun,
    FruitRunOutcome,
    FruitStage,
    ProcessedArtifact,
    RunStatus,
    RunTrigger,
    StagePrediction,
    StageRecord,
    StageStatus,
)
from app.fruit.settings import FruitSettings
from app.fruit.source import FruitSource, InMemoryFruitSource, SqlFruitSource
from app.fruit.store import (
    ArtifactStore,
    InMemoryArtifactStore,
    InMemoryStageStore,
    ProcessedFrameStore,
    SqlStageStore,
    StageStore,
)
from app.fruit.worker import (
    FruitRunExecutor,
    FruitStaleRecovery,
    HttpFruitStages,
    PlatformRunFinisher,
    RecordingFinisher,
    RunFinisher,
    StageClient,
    StageOutcome,
    StageRequest,
    StageTimeout,
)

__all__ = [
    "ArtifactStore",
    "COUNT_QUEUE",
    "ClaimedRun",
    "FruitCadence",
    "FruitDispatcher",
    "FruitMetrics",
    "FruitProfile",
    "FruitRun",
    "FruitRunExecutor",
    "FruitRunOutcome",
    "FruitRuntime",
    "FruitSettings",
    "FruitSource",
    "FruitStage",
    "FruitStaleRecovery",
    "HttpFruitStages",
    "InMemoryArtifactStore",
    "InMemoryFruitSource",
    "InMemoryStageStore",
    "PlatformRunFinisher",
    "ProcessedArtifact",
    "ProcessedFrameStore",
    "QUALITY_QUEUE",
    "RecordingFinisher",
    "RunFinisher",
    "RunStatus",
    "RunTrigger",
    "SqlFruitSource",
    "SqlStageStore",
    "StageClient",
    "StageOutcome",
    "StagePrediction",
    "StageRecord",
    "StageRequest",
    "StageStatus",
    "StageStore",
    "StageTimeout",
    "SweepReport",
    "attach_to_scheduler",
    "build_fruit_runtime",
    "build_stage_envelope",
]
