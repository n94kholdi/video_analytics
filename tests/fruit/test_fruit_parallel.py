"""Fruit stages: sequential vs parallel on the same pallet crop."""

from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest

from app.fruit.dispatcher import FruitRuntime
from app.fruit.model import FruitStage, RunStatus, StageStatus
from app.fruit.settings import FruitSettings
from app.fruit.testing import (
    FakeClock,
    FakeQuality,
    FakeSam,
    build_harness,
    make_profile,
)


def _parallel(settings: FruitSettings) -> FruitSettings:
    return replace(settings, stage_mode="parallel_resident")


def wait_for(predicate, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


class BlockingSam(FakeSam):
    """Count blocks until quality starts: proves the stages overlap."""

    def __init__(self, quality_started: threading.Event) -> None:
        super().__init__()
        self.quality_started = quality_started

    def run(self, request):  # noqa: ANN001 - test double
        if not self.quality_started.wait(timeout=5.0):
            raise RuntimeError("quality never started while count was running")
        return super().run(request)


class SignallingQuality(FakeQuality):
    def __init__(self, quality_started: threading.Event) -> None:
        super().__init__()
        self.quality_started = quality_started

    def run(self, request):  # noqa: ANN001 - test double
        self.quality_started.set()
        return super().run(request)


def test_stage_mode_parses_and_defaults_to_sequential():
    assert FruitSettings(stage_mode="parallel_resident").parallel_stages is True
    assert FruitSettings().stage_mode == "sequential_resident"
    assert FruitSettings().parallel_stages is False
    parsed = FruitSettings.from_environ({"FRUIT_SAMPLING_MODE": "parallel_resident"})
    assert parsed.parallel_stages is True
    with pytest.raises(ValueError):
        FruitSettings(stage_mode="sideways")


def test_parallel_runs_sam_and_qwen_together_and_merges_once(clock: FakeClock, settings):
    quality_started = threading.Event()
    harness = build_harness(
        clock,
        _parallel(settings),
        sam=BlockingSam(quality_started),
        quality=SignallingQuality(quality_started),
    )
    aligned = -(-int(clock.now) // 1800) * 1800
    clock.now = float(aligned)
    harness.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30), next_due_at=clock.now
    )
    runtime = FruitRuntime(dispatcher=harness.dispatcher, consumers=2)
    runtime.start()
    try:
        harness.sweep()
        run = harness.source.runs()[0]
        assert wait_for(lambda: harness.finisher.by_run(run.run_id))
    finally:
        runtime.stop()

    outcomes = harness.finisher.by_run(run.run_id)
    assert len(outcomes) == 1
    outcome = outcomes[0]
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.fruit_count == 10
    assert outcome.quality is not None
    # Merge happened once, at finish: count context plus the ROI verdict.
    assert outcome.quality["freshness_score"] == 82.5
    assert "counted_fruits_total" in outcome.quality

    count = harness.stage_record(run.run_id, FruitStage.COUNT)
    quality = harness.stage_record(run.run_id, FruitStage.QUALITY)
    assert count.status is StageStatus.SUCCEEDED
    assert quality.status is StageStatus.SUCCEEDED
    assert count.artifact_ref is not None
    # Quality scored the prepared crop; it did not store a second image.
    assert quality.artifact_ref is None
    assert harness.metrics.artifacts_saved == 1


def test_parallel_falls_back_when_prepare_is_unavailable(clock: FakeClock, settings):
    class NoPrepareSam:
        def __init__(self) -> None:
            self.inner = FakeSam()

        def run(self, request):  # noqa: ANN001 - test double
            return self.inner.run(request)

    harness = build_harness(
        clock,
        _parallel(settings),
        sam=NoPrepareSam(),
        quality=FakeQuality(),
    )
    aligned = -(-int(clock.now) // 1800) * 1800
    clock.now = float(aligned)
    harness.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30), next_due_at=clock.now
    )
    runtime = FruitRuntime(dispatcher=harness.dispatcher, consumers=2)
    runtime.start()
    try:
        harness.sweep()
        run = harness.source.runs()[0]
        assert wait_for(lambda: harness.finisher.by_run(run.run_id))
    finally:
        runtime.stop()

    outcome = harness.finisher.by_run(run.run_id)[0]
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.quality is not None
    quality = harness.stage_record(run.run_id, FruitStage.QUALITY)
    assert quality.status is StageStatus.SUCCEEDED
    assert harness.metrics.artifacts_saved == 1


def test_parallel_quality_failure_keeps_the_count(clock: FakeClock, settings):
    harness = build_harness(
        clock,
        _parallel(settings),
        sam=FakeSam(),
        quality=FakeQuality(fail_cameras={"cam-000"}),
    )
    aligned = -(-int(clock.now) // 1800) * 1800
    clock.now = float(aligned)
    harness.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30), next_due_at=clock.now
    )
    runtime = FruitRuntime(dispatcher=harness.dispatcher, consumers=2)
    runtime.start()
    try:
        harness.sweep()
        run = harness.source.runs()[0]
        assert wait_for(lambda: harness.finisher.by_run(run.run_id))
    finally:
        runtime.stop()

    outcome = harness.finisher.by_run(run.run_id)[0]
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.fruit_count == 10
    assert outcome.quality is None
