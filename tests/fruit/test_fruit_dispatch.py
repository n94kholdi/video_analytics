"""Claim, two-stage trace, failure isolation, retry, timeout, and manual runs."""

from __future__ import annotations

import pytest

from app.fruit.model import FruitStage, RunStatus, StageStatus
from app.fruit.testing import FakeQuality, FakeSam, build_harness, make_profile


def test_count_and_quality_are_two_traceable_stages(harness) -> None:
    aligned = -(-int(harness.clock.now) // 1800) * 1800
    harness.clock.now = float(aligned)
    harness.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30),
        next_due_at=harness.clock.now,
    )

    report = harness.sweep()
    assert report.due == 1
    assert report.enqueued == 1
    harness.drain()

    run = harness.source.runs()[0]
    count = harness.stage_record(run.run_id, FruitStage.COUNT)
    quality = harness.stage_record(run.run_id, FruitStage.QUALITY)
    assert count is not None and count.status is StageStatus.SUCCEEDED
    assert quality is not None and quality.status is StageStatus.SUCCEEDED
    assert count.prediction and count.prediction["fruit_count"] == 10
    assert quality.prediction and quality.prediction["freshness_score"] == 82.5
    # Exactly one processed image per run: quality reuses the count artifact.
    assert count.artifact_ref == quality.artifact_ref

    outcomes = harness.finisher.by_run(run.run_id)
    assert len(outcomes) == 1
    assert outcomes[0].status is RunStatus.SUCCEEDED
    assert outcomes[0].fruit_count == 10
    assert outcomes[0].quality is not None
    assert harness.metrics.artifacts_saved == 1


def test_quality_failure_keeps_the_count(harness) -> None:
    aligned = -(-int(harness.clock.now) // 1800) * 1800
    harness.clock.now = float(aligned)
    h = build_harness(
        harness.clock,
        harness.settings,
        sam=FakeSam(),
        quality=FakeQuality(fail_cameras={"cam-000"}),
    )
    h.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30),
        next_due_at=h.clock.now,
    )

    h.sweep()
    h.drain()

    run = h.source.runs()[0]
    quality = h.stage_record(run.run_id, FruitStage.QUALITY)
    assert quality is not None and quality.status is StageStatus.FAILED
    outcome = h.finisher.by_run(run.run_id)[0]
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.fruit_count == 10
    assert outcome.quality is None
    assert outcome.error


def test_one_failed_camera_does_not_stop_the_others(harness) -> None:
    clock = harness.clock
    h = build_harness(
        clock,
        harness.settings,
        sam=FakeSam(fail_cameras={"cam-001"}),
        quality=FakeQuality(),
    )
    for index in range(5):
        h.source.add_profile(make_profile(index), next_due_at=clock.now)

    report = h.sweep()
    assert report.due == 5
    h.drain()

    outcomes = h.finisher.outcomes
    succeeded = {item.camera_id for item in outcomes if item.status is RunStatus.SUCCEEDED}
    assert succeeded == {"cam-000", "cam-002", "cam-003", "cam-004"}
    assert any(run.status is RunStatus.FAILED for run in h.source.runs())
    assert h.metrics.failed >= 1
    # The failed item reached the DLQ instead of looping forever.
    assert h.broker.dlq_entries("q.sam.fruit")


def test_transient_failure_is_retried_once(harness) -> None:
    clock = harness.clock
    h = build_harness(
        clock,
        harness.settings,
        sam=FakeSam(fail_once={"cam-000"}),
        quality=FakeQuality(),
    )
    h.source.add_profile(make_profile(0), next_due_at=clock.now)

    h.sweep()
    h.drain()

    run = h.source.runs()[0]
    count = h.stage_record(run.run_id, FruitStage.COUNT)
    assert count is not None and count.status is StageStatus.SUCCEEDED
    assert count.attempt == 2
    assert h.metrics.completed == 1
    assert h.finisher.by_run(run.run_id)[0].status is RunStatus.SUCCEEDED


def test_timeout_marks_the_stage_and_keeps_others_running(harness) -> None:
    clock = harness.clock
    h = build_harness(
        clock,
        harness.settings,
        sam=FakeSam(timeout_cameras={"cam-000"}),
        quality=FakeQuality(),
    )
    for index in range(3):
        h.source.add_profile(make_profile(index), next_due_at=clock.now)

    h.sweep()
    h.drain()

    timed_out = [
        run for run in h.source.runs() if run.camera_id == "cam-000"
    ]
    assert timed_out and timed_out[0].status is RunStatus.FAILED
    completed = [
        item for item in h.finisher.outcomes if item.status is RunStatus.SUCCEEDED
    ]
    assert {item.camera_id for item in completed} == {"cam-001", "cam-002"}
    assert h.metrics.timed_out >= 1


def test_manual_run_is_claimed_and_preserved(harness) -> None:
    harness.source.add_profile(make_profile(0), next_due_at=None)
    manual = harness.source.add_manual_run(
        "cam-000", scheduled_for=harness.clock.now
    )

    report = harness.sweep()
    assert report.manual == 1
    assert report.due == 0
    harness.drain()

    outcome = harness.finisher.by_run(manual.run_id)
    assert outcome and outcome[0].status is RunStatus.SUCCEEDED
    assert harness.source.run(manual.run_id).status is RunStatus.SUCCEEDED
    assert harness.metrics.manual_claimed == 1


def test_manual_reserve_is_not_consumed_by_scheduled_work(harness) -> None:
    for index in range(10):
        harness.source.add_profile(make_profile(index), next_due_at=harness.clock.now)
    harness.source.add_profile(make_profile(99), next_due_at=None)
    harness.source.add_manual_run("cam-099", scheduled_for=harness.clock.now)

    report = harness.sweep()
    # Manual is claimed first and keeps one claim slot reserved in the same batch.
    assert report.manual == 1
    assert report.due == 10
    assert report.enqueued == 11


def test_manual_rate_cap_bounds_a_user(harness) -> None:
    harness.source.add_profile(make_profile(0), next_due_at=None)
    for _ in range(20):
        harness.source.add_manual_run(
            "cam-000", scheduled_for=harness.clock.now, quality_requested=False
        )
    claimed = 0
    for _ in range(25):
        claimed += harness.sweep().manual
        harness.drain()
        harness.clock.advance(1.0)
    assert claimed == harness.settings.manual_jobs_per_minute
    # Every refused sweep is counted with a reason, never silently dropped.
    assert harness.metrics.manual_rejected > 0


def test_duplicate_camera_job_is_not_admitted_twice(harness) -> None:
    harness.source.add_profile(make_profile(0), next_due_at=harness.clock.now)
    first = harness.sweep()
    assert first.enqueued == 1
    # Force a second due profile claim while the first is still queued.
    harness.source.state("cam-000").next_due_at = harness.clock.now
    second = harness.sweep()
    assert second.duplicate == 1
    assert second.enqueued == 0
