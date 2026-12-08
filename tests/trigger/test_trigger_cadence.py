"""Cadence: periodic every 120s, trigger every 30s until a 60s clear."""

from __future__ import annotations

from datetime import datetime, timezone

from app.postprocess.engine import TriggerEngine
from app.postprocess.observation import LightObservation
from app.postprocess.settings import IncidentSettings, PeriodicSettings, TriggerSettings
from app.queue.testing import FakeClock

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def crowd(camera_id: str, at: float, people: int) -> LightObservation:
    return LightObservation(
        camera_id=camera_id,
        site_id="site-1",
        captured_at_utc=NOW,
        monotonic_ts=at,
        frame_width=100,
        frame_height=100,
        people_count=people,
    )


def consume(broker, queue: str = "q.vlm.incident") -> list:
    """Simulate the VLM worker: dequeue and ack so dedupe is released."""

    items = []
    while (item := broker.dequeue([queue])) is not None:
        broker.ack(item)
        items.append(item)
    return items


def test_periodic_default_is_120_seconds_from_config():
    settings = IncidentSettings.from_environ({})
    assert settings.periodic.enabled is True
    assert settings.periodic.interval_seconds == 120.0


def test_periodic_slots_are_one_per_120_seconds(clock: FakeClock, broker, wall_clock):
    engine = TriggerEngine(
        IncidentSettings(), broker, clock=clock, wall_clock=wall_clock
    )
    start = clock.value
    dues = []
    moment = start
    for _ in range(10):
        due = engine.periodic_due("camera-1", now=moment)
        assert due is not None
        dues.append(due)
        moment = due

    gaps = [second - first for first, second in zip(dues, dues[1:])]
    assert all(96.0 <= gap <= 132.0 for gap in gaps), gaps
    assert all(gap >= 120.0 * 0.8 for gap in gaps)
    assert all(due < moment + 133.0 for due in dues)
    # Ten slots covered roughly 20 minutes, not a burst.
    assert 18 * 60 <= dues[-1] - start <= 22 * 60


def test_periodic_respects_configured_interval(clock: FakeClock, broker, wall_clock):
    settings = IncidentSettings(periodic=PeriodicSettings(interval_seconds=300.0))
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    first = engine.periodic_due("camera-1")
    second = engine.periodic_due("camera-1", now=first)
    assert 240.0 <= second - first <= 330.0


def test_periodic_disabled_returns_no_slot(clock: FakeClock, broker, wall_clock):
    settings = IncidentSettings(periodic=PeriodicSettings(enabled=False))
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    assert engine.periodic_due("camera-1") is None


def test_trigger_fires_every_30_seconds_until_clear_then_stops(
    clock: FakeClock, broker, wall_clock
):
    settings = IncidentSettings()
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    fired_at: list[float] = []

    # Crowded from t=0 to t=99, clear from t=100 onwards.
    for second in range(0, 400):
        outcome = engine.ingest(
            crowd("camera-1", float(second), 12 if second < 100 else 0)
        )
        if outcome.fired:
            fired_at.append(float(second))
        consume(broker)
        clock.advance(1.0)

    assert fired_at == [0.0, 30.0, 60.0, 90.0], fired_at
    assert engine.gate.is_active("camera-1") is False
    assert broker.depth("q.vlm.incident") == 0


def test_clear_window_is_60_seconds(clock: FakeClock, broker, wall_clock):
    engine = TriggerEngine(IncidentSettings(), broker, clock=clock, wall_clock=wall_clock)
    assert len(engine.ingest(crowd("camera-1", 0.0, 12)).fired) == 1
    consume(broker)

    clock.advance(100.0)
    decision = engine.ingest(crowd("camera-1", clock.value, 0))
    assert decision.gate is not None
    assert decision.gate.reason == "clear_wait"
    assert decision.gate.clear_remaining_seconds == 60.0
    assert engine.gate.is_active("camera-1") is True

    clock.advance(59.0)
    assert engine.ingest(crowd("camera-1", clock.value, 0)).gate.active is True
    clock.advance(1.0)
    cleared = engine.ingest(crowd("camera-1", clock.value, 0)).gate
    assert cleared.reason == "cleared"
    assert cleared.active is False


def test_condition_reappearing_inside_clear_window_is_a_continuation(
    clock: FakeClock, broker, wall_clock
):
    engine = TriggerEngine(IncidentSettings(), broker, clock=clock, wall_clock=wall_clock)
    engine.ingest(crowd("camera-1", 0.0, 12))
    consume(broker)
    clock.advance(100.0)
    engine.ingest(crowd("camera-1", clock.value, 0))
    clock.advance(30.0)
    resumed = engine.ingest(crowd("camera-1", clock.value, 12))
    assert len(resumed.fired) == 1
    assert resumed.gate.reason == "repeat"
    assert engine.gate.is_active("camera-1") is True


def test_trigger_disabled_removes_all_load(clock: FakeClock, broker, wall_clock):
    settings = IncidentSettings(trigger=TriggerSettings(enabled=False))
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    for second in range(0, 300, 10):
        outcome = engine.ingest(crowd("camera-1", float(second), 50))
        assert outcome.disabled is True
        assert outcome.fired == ()
        clock.advance(10.0)
    assert broker.depth("q.vlm.incident") == 0
    assert engine.metrics.snapshot()["trigger_disabled_total"] == 30
