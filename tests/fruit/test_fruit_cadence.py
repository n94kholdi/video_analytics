"""Cadence: 5/30/60 minutes, stable phase, bounded jitter, no burst replay."""

from __future__ import annotations

import pytest

from app.fruit.cadence import FruitCadence
from app.fruit.testing import FakeClock, make_profile


class TestPhaseAndJitter:
    def test_eighty_cameras_spread_within_the_jitter_window(self) -> None:
        cadence = FruitCadence(jitter_ratio=0.1, jitter_window_seconds=60.0)
        profiles = [make_profile(index) for index in range(80)]
        now = 1_760_000_000.0
        starts = cadence.spread(profiles, now)
        offsets = [value - now for value in starts.values()]
        assert len(offsets) == 80
        assert max(offsets) <= 60.0 + 1e-6
        assert min(offsets) >= 0.0
        # 80 cameras must not share one start time.
        assert len({round(value, 3) for value in offsets}) > 70
        assert max(offsets) - min(offsets) > 50.0

    def test_phase_is_stable_across_processes(self) -> None:
        cadence = FruitCadence()
        profile = make_profile(1)
        first = cadence.next_due(profile, 1_760_000_000.0)
        second = FruitCadence().next_due(profile, 1_760_000_000.0)
        assert first == second

    def test_missed_window_advances_instead_of_replaying(self) -> None:
        cadence = FruitCadence()
        profile = make_profile(2, count_minutes=5)
        now = 1_760_000_000.0
        after_miss = cadence.next_due(profile, now + 25 * 60.0)
        delta = after_miss - (now + 25 * 60.0)
        # Slot alignment (<= one interval) plus jitter; at least the 0.8x gap.
        assert 240.0 <= delta <= 540.0
        # One future slot, not 25 replayed ones.
        assert after_miss - (now + 25 * 60.0) >= 5 * 60.0 * 0.8


class TestQualityCadence:
    @pytest.mark.parametrize(
        ("count", "quality", "expected_ratio"),
        [(5, 60, 12), (5, 30, 6), (30, 60, 2), (60, 60, 1)],
    )
    def test_quality_runs_on_every_nth_count_slot(
        self, count: int, quality: int, expected_ratio: int
    ) -> None:
        cadence = FruitCadence()
        hits = 0
        for slot in range(expected_ratio * 4):
            now = slot * count * 60.0
            if cadence.quality_due(now, count, quality):
                hits += 1
        assert hits == 4

    def test_quality_interval_must_divide_count_interval(self) -> None:
        cadence = FruitCadence()
        assert cadence.quality_due(0.0, 30, 45) is False
        assert cadence.quality_due(0.0, 30, 60) is True


def test_all_three_intervals_hold_their_rate(harness) -> None:
    """A 1800s window must produce the configured number of runs per camera."""

    start = harness.clock.now
    for index in range(12):
        minutes = (5, 30, 60)[index % 3]
        profile = make_profile(index, count_minutes=minutes, quality_minutes=minutes * 2)
        harness.source.add_profile(profile, next_due_at=start)

    for _ in range(1800):
        harness.clock.advance(1.0)
        harness.sweep()
        harness.drain()

    per_camera: dict[int, list[int]] = {5: [], 30: [], 60: []}
    counts: dict[str, int] = {}
    for run in harness.source.runs():
        profile = harness.source.profile(run.camera_id)
        assert profile is not None
        counts[run.camera_id] = counts.get(run.camera_id, 0) + 1
    for camera_id, total in counts.items():
        profile = harness.source.profile(camera_id)
        assert profile is not None
        per_camera[profile.count_interval_minutes].append(total)

    def mean(values: list[int]) -> float:
        return sum(values) / len(values)

    # 1800s at 5/30/60 minutes: 6/1/1 slots, plus the t=0 slot.
    assert 6 <= mean(per_camera[5]) <= 7.5
    assert 1 <= mean(per_camera[30]) <= 2
    assert 1 <= mean(per_camera[60]) <= 2


def test_quality_is_traceable_on_its_own_slot(harness) -> None:
    profile = make_profile(0, count_minutes=5, quality_minutes=30)
    # Align to a 30-minute slot so the quality rule is deterministic.
    aligned = -(-int(harness.clock.now) // 1800) * 1800
    harness.clock.now = float(aligned)
    harness.source.add_profile(profile, next_due_at=harness.clock.now)
    harness.sweep()
    harness.drain()
    runs = harness.source.runs()
    assert len(runs) == 1
    assert runs[0].quality_requested is True


def test_clock_is_injected() -> None:
    clock = FakeClock(1_700_000_000.0)
    assert clock() == 1_700_000_000.0
