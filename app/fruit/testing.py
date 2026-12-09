"""Test doubles and a harness for the fruit sampler.

They live in the package so the load script and the pytest suite share one
definition. Nothing here is imported by a production path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from app.fruit.cadence import FruitCadence
from app.fruit.dispatcher import FruitDispatcher
from app.fruit.model import FruitMetrics, FruitProfile, StagePrediction
from app.fruit.settings import FruitSettings
from app.fruit.source import InMemoryFruitSource
from app.fruit.store import InMemoryArtifactStore, InMemoryStageStore
from app.fruit.worker import (
    FruitRunExecutor,
    FruitStaleRecovery,
    RecordingFinisher,
    StageTimeout,
)
from app.queue.memory import InMemoryBroker


class FakeClock:
    def __init__(self, start: float = 1_760_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@dataclass
class FakeSam:
    """Deterministic SAM stage: counts 10 fruits and returns one processed frame."""

    fail_cameras: set[str] = field(default_factory=set)
    timeout_cameras: set[str] = field(default_factory=set)
    no_image_cameras: set[str] = field(default_factory=set)
    fail_once: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)

    def prepare(self, request):  # noqa: ANN001 - test double
        camera = request.profile.camera_id
        return {
            "service_job_id": f"job-{camera}",
            "crop_box": [0, 0, 10, 10],
            "_parallel": True,
            "_skip_artifact": True,
        }

    def run(self, request):  # noqa: ANN001 - test double
        camera = request.profile.camera_id
        self.calls.append(camera)
        if camera in self.fail_once:
            self.fail_once.discard(camera)
            raise RuntimeError("transient sam failure")
        if camera in self.timeout_cameras:
            raise StageTimeout("sam deadline exceeded")
        if camera in self.fail_cameras:
            raise RuntimeError("sam failed")
        image = None if camera in self.no_image_cameras else b"\xff\xd8processed"
        return StagePrediction(
            payload={
                "fruit_count": 10,
                "processed_frames": 1,
                "total_observations": 10,
                "service_job_id": f"job-{camera}",
                "size_statistics": {"count": 10},
                "frames": [
                    {
                        "fruits": [{"box": [1, 1, 5, 5]}],
                        "image_width": 10,
                        "image_height": 10,
                    }
                ],
            },
            image=image,
        )


@dataclass
class FakeQuality:
    fail_cameras: set[str] = field(default_factory=set)
    timeout_cameras: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)

    def run(self, request):  # noqa: ANN001 - test double
        camera = request.profile.camera_id
        self.calls.append(camera)
        if camera in self.timeout_cameras:
            raise StageTimeout("quality deadline exceeded")
        if camera in self.fail_cameras:
            raise RuntimeError("quality failed")
        return StagePrediction(
            payload={"freshness_score": 82.5, "grade": "A", "evaluated_fruits_count": 10},
            image=b"\xff\xd8processed",
        )


def make_profile(
    index: int,
    *,
    count_minutes: int = 5,
    quality_minutes: int = 60,
    quality_enabled: bool = True,
) -> FruitProfile:
    camera = f"cam-{index:03d}"
    return FruitProfile(
        camera_id=camera,
        stream_url=f"rtsp://example/{camera}",
        pallet_type="standard_large",
        corners=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
        count_interval_minutes=count_minutes,
        quality_interval_minutes=quality_minutes,
        quality_enabled=quality_enabled,
    )


@dataclass
class Harness:
    clock: FakeClock
    settings: FruitSettings
    cadence: FruitCadence
    source: InMemoryFruitSource
    broker: InMemoryBroker
    stages: InMemoryStageStore
    artifacts: InMemoryArtifactStore
    finisher: RecordingFinisher
    executor: FruitRunExecutor
    dispatcher: FruitDispatcher
    metrics: FruitMetrics
    sam: FakeSam
    quality: FakeQuality

    def sweep(self):
        return self.dispatcher.sweep()

    def drain(self, steps: int = 100) -> None:
        for _ in range(steps):
            if self.dispatcher.consume(max_items=1) == 0:
                return

    def stale(self):
        return FruitStaleRecovery(
            source=self.source,
            stages=self.stages,
            executor=self.executor,
            settings=self.settings,
            metrics=self.metrics,
            clock=self.clock,
        ).sweep()

    def stage_record(self, run_id: str, stage):
        return self.stages.get(run_id, stage)


def build_harness(
    clock: FakeClock,
    settings: FruitSettings,
    *,
    sam: FakeSam | None = None,
    quality: FakeQuality | None = None,
) -> Harness:
    cadence = FruitCadence(
        jitter_ratio=settings.jitter_ratio,
        jitter_window_seconds=settings.jitter_window_seconds,
    )
    source = InMemoryFruitSource(cadence=cadence)
    broker = InMemoryBroker(clock=clock)
    stages = InMemoryStageStore()
    artifacts = InMemoryArtifactStore()
    finisher = RecordingFinisher()
    metrics = FruitMetrics()
    sam = sam or FakeSam()
    quality = quality or FakeQuality()
    executor = FruitRunExecutor(
        sam=sam,
        quality=quality,
        artifacts=artifacts,
        stages=stages,
        finisher=finisher,
        settings=settings,
        metrics=metrics,
        clock=clock,
    )
    dispatcher = FruitDispatcher(
        source=source,
        broker=broker,
        executor=executor,
        stages=stages,
        settings=settings,
        metrics=metrics,
        cadence=cadence,
        clock=clock,
    )
    return Harness(
        clock=clock,
        settings=settings,
        cadence=cadence,
        source=source,
        broker=broker,
        stages=stages,
        artifacts=artifacts,
        finisher=finisher,
        executor=executor,
        dispatcher=dispatcher,
        metrics=metrics,
        sam=sam,
        quality=quality,
    )


@dataclass(frozen=True)
class LoadResult:
    cameras: int
    interval_minutes: int
    duration_seconds: int
    due: int
    completed: int
    failed: int
    dropped: int
    duplicate: int
    max_depth: int
    final_depth: int
    mean_runs_per_camera: float
    min_gap_seconds: float
    p95_lateness_seconds: float


def run_simulation(
    harness: Harness,
    *,
    cameras: int = 80,
    interval_minutes: int = 5,
    duration_seconds: int = 1800,
    sweep_every_seconds: int = 15,
    stages_per_second: int = 4,
    quality: bool = True,
) -> LoadResult:
    """Advance a fake clock; each simulated second services a bounded batch."""

    start = harness.clock.now
    for index in range(cameras):
        harness.source.add_profile(
            make_profile(
                index,
                count_minutes=interval_minutes,
                quality_minutes=interval_minutes * 2,
                quality_enabled=quality,
            ),
            next_due_at=start,
        )

    max_depth = 0
    for second in range(duration_seconds):
        harness.clock.advance(1.0)
        if second % sweep_every_seconds == 0:
            harness.sweep()
        harness.dispatcher.consume(max_items=stages_per_second)
        depth = harness.broker.depth("q.sam.fruit") + harness.broker.depth("q.vlm.fruit")
        max_depth = max(max_depth, depth)

    harness.drain(steps=10_000)
    final_depth = harness.broker.depth("q.sam.fruit") + harness.broker.depth("q.vlm.fruit")

    per_camera: dict[str, list[float]] = {}
    for run in harness.source.runs():
        per_camera.setdefault(run.camera_id, []).append(run.scheduled_for)

    gaps: list[float] = []
    lateness: list[float] = []
    for run in harness.source.runs():
        if run.started_at is not None:
            lateness.append(max(0.0, run.started_at - run.scheduled_for))
    for times in per_camera.values():
        ordered = sorted(times)
        gaps.extend(b - a for a, b in zip(ordered, ordered[1:]))

    lateness.sort()
    p95 = lateness[int(0.95 * (len(lateness) - 1))] if lateness else 0.0
    completed = sum(1 for item in harness.finisher.outcomes if item.status.value == "SUCCEEDED")
    failed = sum(1 for item in harness.finisher.outcomes if item.status.value == "FAILED")

    return LoadResult(
        cameras=cameras,
        interval_minutes=interval_minutes,
        duration_seconds=duration_seconds,
        due=harness.metrics.due,
        completed=completed,
        failed=failed,
        dropped=harness.metrics.dropped,
        duplicate=harness.metrics.duplicate,
        max_depth=max_depth,
        final_depth=final_depth,
        mean_runs_per_camera=mean(len(times) for times in per_camera.values()),
        min_gap_seconds=min(gaps) if gaps else 0.0,
        p95_lateness_seconds=p95,
    )
