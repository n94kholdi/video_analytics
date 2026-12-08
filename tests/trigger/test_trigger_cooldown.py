"""Cooldown suppression: a duplicate trigger is not consumed during cooldown."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.models import Event
from app.postprocess.cooldown import CooldownTracker
from app.postprocess.observation import LightObservation
from app.postprocess.rules import INTRUSION, PERSON_COUNT, dedupe_key
from app.postprocess.settings import IncidentSettings
from app.postprocess.engine import TriggerEngine
from app.queue.testing import FakeClock

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def intrusion_event(event_id: str = "e-1") -> Event:
    return Event(
        event_id=event_id,
        event_type="restricted_area_confirmed",
        camera_id="camera-1",
        timestamp=100.0,
        track_id=7,
        zone_id="zone-a",
    )


def test_tracker_blocks_until_cooldown_elapses():
    clock = FakeClock(start=0.0)
    tracker = CooldownTracker(clock=clock)
    assert tracker.admit("k", 30.0).allowed is True
    clock.advance(29.9)
    decision = tracker.check("k", 30.0)
    assert decision.allowed is False
    assert decision.remaining_seconds > 0
    clock.advance(0.1)
    assert tracker.admit("k", 30.0).allowed is True


def test_tracker_is_per_key():
    clock = FakeClock(start=0.0)
    tracker = CooldownTracker(clock=clock)
    assert tracker.admit("camera-1|rule.a|zone:z1", 300.0).allowed
    assert tracker.admit("camera-1|rule.a|zone:z2", 300.0).allowed
    assert tracker.admit("camera-2|rule.a|zone:z1", 300.0).allowed
    assert not tracker.admit("camera-1|rule.a|zone:z1", 300.0).allowed


def test_tracker_state_is_bounded_and_expires():
    clock = FakeClock(start=0.0)
    tracker = CooldownTracker(clock=clock, retention_seconds=10.0, max_keys=3)
    for index in range(5):
        tracker.admit(f"k{index}", 1.0)
    assert len(tracker) <= 3
    clock.advance(11.0)
    tracker.purge()
    assert len(tracker) == 0


def test_1000_duplicate_events_fire_once_per_cooldown(
    clock: FakeClock, broker, wall_clock, settings: IncidentSettings
):
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    for index in range(1000):
        outcome = engine.ingest_event(intrusion_event(event_id=f"e-{index}"))
        assert outcome is not None
        if index == 0:
            assert len(outcome.fired) == 1
        else:
            assert outcome.fired == ()
            assert outcome.suppressed["cooldown"] == 1
    assert broker.depth("q.vlm.incident") == 1
    key = dedupe_key("camera-1", INTRUSION.rule_id, zone_id="zone-a")
    assert engine.cooldown.check(key, 60.0).allowed is False


def test_cooldown_releases_after_rule_interval(
    clock: FakeClock, broker, wall_clock, settings: IncidentSettings
):
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    assert len(engine.ingest_event(intrusion_event()).fired) == 1
    while (item := broker.dequeue(["q.vlm.incident"])) is not None:
        broker.ack(item)
    clock.advance(59.0)
    assert engine.ingest_event(intrusion_event("e-2")).fired == ()
    clock.advance(1.0)
    assert len(engine.ingest_event(intrusion_event("e-3")).fired) == 1
    assert broker.depth("q.vlm.incident") == 1


def test_crowding_cooldown_matches_repeat_interval(
    clock: FakeClock, broker, wall_clock, settings: IncidentSettings
):
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)

    def crowd(at: float):
        return LightObservation(
            camera_id="camera-1",
            site_id="site-1",
            captured_at_utc=NOW,
            monotonic_ts=at,
            frame_width=100,
            frame_height=100,
            people_count=12,
        )

    clock.advance(0.0)
    assert len(engine.ingest(crowd(clock.value)).fired) == 1
    while (item := broker.dequeue(["q.vlm.incident"])) is not None:
        broker.ack(item)
    clock.advance(29.0)
    assert engine.ingest(crowd(clock.value)).fired == ()
    clock.advance(1.0)
    fired = engine.ingest(crowd(clock.value)).fired
    assert len(fired) == 1
    assert fired[0].event.rule_id == PERSON_COUNT.rule_id


def test_queue_dedupe_is_the_second_layer(
    clock: FakeClock, broker, wall_clock, settings: IncidentSettings
):
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    key = dedupe_key("camera-1", INTRUSION.rule_id, zone_id="zone-a")
    # Simulate the same job already in flight in the queue.
    first = engine.ingest_event(intrusion_event())
    assert len(first.fired) == 1
    engine.cooldown.release(key)
    second = engine.ingest_event(intrusion_event("e-2"))
    assert second.fired == ()
    assert second.suppressed["queue_dedupe"] == 1
