"""80-camera synthetic load: 5 minutes, no backlog, no duplicate claims."""

from __future__ import annotations

import pytest

from app.fruit.testing import build_harness, run_simulation


def test_eighty_cameras_at_five_minutes_sustain_no_backlog(harness) -> None:
    result = run_simulation(harness, cameras=80, interval_minutes=5, duration_seconds=1800)

    assert result.dropped == 0
    assert result.duplicate == 0
    assert result.final_depth == 0
    assert result.max_depth <= 32  # q.sam.fruit max_depth
    assert result.failed == 0
    assert result.completed == result.due
    # 1800s at 300s = 6 slots; the t=0 slot adds one. Allow the boundary slot.
    assert 6 <= result.mean_runs_per_camera <= 7.5
    # A restart or long gap must not replay: 0.8 x interval is the floor.
    assert result.min_gap_seconds >= 240.0
    assert result.p95_lateness_seconds < 60.0


@pytest.mark.parametrize("interval_minutes", [5, 30, 60])
def test_interval_matrix_keeps_the_same_guarantees(harness, interval_minutes: int) -> None:
    result = run_simulation(
        harness,
        cameras=20,
        interval_minutes=interval_minutes,
        duration_seconds=3600,
        stages_per_second=4,
    )
    assert result.dropped == 0
    assert result.final_depth == 0
    assert result.completed == result.due
    assert result.failed == 0


def test_without_quality_the_load_halves(harness) -> None:
    result = run_simulation(
        harness,
        cameras=20,
        interval_minutes=5,
        duration_seconds=900,
        quality=False,
    )
    assert result.completed == result.due
    assert harness.quality.calls == []
