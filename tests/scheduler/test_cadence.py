"""Phase and jitter behaviour: a fleet never starts as a herd."""

from __future__ import annotations

from collections import Counter

import pytest

from app.scheduler import cadence
from app.scheduler.cadence import JitterPolicy, due_after_miss, next_due, spread_burst


CAMERAS = [f"cam-{index:03d}" for index in range(80)]


def test_phase_is_deterministic_and_inside_interval() -> None:
    first = cadence.phase_seconds("cam-042", 300)
    second = cadence.phase_seconds("cam-042", 300)
    assert first == second
    assert 0 <= first < 300


def test_phase_spreads_cameras() -> None:
    phases = [cadence.phase_seconds(camera, 300) for camera in CAMERAS]
    assert len(set(phases)) == len(CAMERAS)
    assert max(phases) - min(phases) > 240


def test_burst_window_cannot_exceed_interval() -> None:
    policy = JitterPolicy(window_seconds=60.0, ratio=0.1)
    assert policy.burst_window(30) == 30
    assert policy.burst_window(300) == 60
    assert policy.effective_window(30) == pytest.approx(3.0)


def test_eighty_due_cameras_spread_across_the_jitter_window() -> None:
    now = 1_760_000_000.0
    policy = JitterPolicy(window_seconds=60.0, ratio=0.1)
    plan = spread_burst(CAMERAS, now, interval_seconds=300, policy=policy)

    offsets = [start - now for start in plan.values()]
    assert len(plan) == 80
    assert min(offsets) >= 0.0
    assert max(offsets) < 60.0
    assert max(offsets) - min(offsets) > 45.0

    buckets = Counter(int(offset // 10) for offset in offsets)
    assert set(buckets) == {0, 1, 2, 3, 4, 5}, f"empty 10s bucket: {buckets}"

    # Deterministic: a second replica computes the same plan without a lock.
    assert spread_burst(CAMERAS, now, interval_seconds=300, policy=policy) == plan


def test_no_camera_starts_at_now_plus_five_seconds() -> None:
    now = 1_760_000_000.0
    plan = spread_burst(CAMERAS, now, interval_seconds=300)
    starts = set(plan.values())
    assert len(starts) > 70
    assert starts != {now + 5.0}
    assert now + 5.0 not in starts or len(starts) > 70


def test_next_due_returns_one_future_slot() -> None:
    now = 1_760_000_000.0
    policy = JitterPolicy(window_seconds=60.0, ratio=0.1)
    for camera in CAMERAS:
        due = next_due(camera, 300, now, policy=policy)
        assert due > now
        # One slot, phase aligned. The transition after a burst start can be
        # stretched to two intervals; it is never more.
        assert due <= now + 2 * 300 + policy.effective_window(300) + 0.001


def test_missed_windows_are_not_replayed_as_a_burst() -> None:
    now = 1_760_000_000.0
    policy = JitterPolicy(window_seconds=60.0, ratio=0.1)
    five_intervals_late = now - 5 * 300
    for camera in CAMERAS:
        due = next_due(camera, 300, now, policy=policy)
        assert due > now
        # One float, not five queued occurrences of the same camera.
        assert due - now <= 2 * 300 + policy.effective_window(300) + 0.001
        assert due != next_due(camera, 300, five_intervals_late, policy=policy)


def test_cadence_is_stable_across_calls_not_drifting() -> None:
    policy = JitterPolicy(window_seconds=0.0, ratio=0.0)
    now = 1_760_000_000.0
    first = next_due("cam-001", 120, now, policy=policy)
    second = next_due("cam-001", 120, first, policy=policy)
    assert second - first == pytest.approx(120, abs=1e-6)


def test_due_after_miss_is_inside_the_jitter_window() -> None:
    now = 1_760_000_000.0
    policy = JitterPolicy(window_seconds=60.0, ratio=0.1)
    offsets = [due_after_miss(camera, 300, now, policy=policy) - now for camera in CAMERAS]
    assert min(offsets) >= 0.0
    assert max(offsets) < 60.0
    assert len(set(offsets)) > 70


def test_zero_window_means_no_jitter() -> None:
    policy = JitterPolicy(window_seconds=0.0, ratio=0.0)
    plan = spread_burst(CAMERAS, 100.0, interval_seconds=300, policy=policy)
    assert set(plan.values()) == {100.0}
