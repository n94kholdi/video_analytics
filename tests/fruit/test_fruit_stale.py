"""Stale-run recovery and timeout live outside the web process."""

from __future__ import annotations

from app.fruit.model import FruitStage, RunStatus, StageStatus
from app.fruit.testing import make_profile


def test_watchdog_fails_a_dead_stage_without_a_request(harness) -> None:
    harness.source.add_profile(
        make_profile(0, quality_enabled=False), next_due_at=harness.clock.now
    )
    claimed = harness.source.claim_due(harness.clock.now, limit=1)
    assert len(claimed) == 1
    run = claimed[0].run

    # A worker claimed the stage but its heartbeat stopped.
    harness.stages.start(run.run_id, FruitStage.COUNT, harness.clock.now, 1)
    harness.clock.advance(harness.settings.stale_after_seconds + 1)

    recovered = harness.stale()
    assert len(recovered) == 1
    record = harness.stage_record(run.run_id, FruitStage.COUNT)
    assert record is not None and record.status is StageStatus.FAILED
    assert harness.source.run(run.run_id).status is RunStatus.FAILED
    assert harness.metrics.stale_recovered == 1


def test_watchdog_leaves_a_live_heartbeat_alone(harness) -> None:
    harness.source.add_profile(
        make_profile(0, quality_enabled=False), next_due_at=harness.clock.now
    )
    run = harness.source.claim_due(harness.clock.now, limit=1)[0].run
    harness.stages.start(run.run_id, FruitStage.COUNT, harness.clock.now, 1)
    harness.clock.advance(harness.settings.stale_after_seconds - 10)
    harness.stages.heartbeat(run.run_id, FruitStage.COUNT, harness.clock.now)

    assert harness.stale() == []
    assert harness.source.run(run.run_id).status is RunStatus.RUNNING


def test_late_worker_cannot_overwrite_a_recovered_stage(harness) -> None:
    harness.source.add_profile(
        make_profile(0, quality_enabled=False), next_due_at=harness.clock.now
    )
    run = harness.source.claim_due(harness.clock.now, limit=1)[0].run
    harness.stages.start(run.run_id, FruitStage.COUNT, harness.clock.now, 1)
    harness.clock.advance(harness.settings.stale_after_seconds + 1)
    harness.stale()

    closed = harness.stages.finish(
        run.run_id,
        FruitStage.COUNT,
        StageStatus.SUCCEEDED,
        harness.clock.now,
        prediction={"fruit_count": 99},
    )
    assert closed is False
    record = harness.stage_record(run.run_id, FruitStage.COUNT)
    assert record is not None and record.status is StageStatus.FAILED
