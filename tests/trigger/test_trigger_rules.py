"""Rule evaluation: thresholds, scopes, and the dedupe key shape."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core.models import Event
from app.postprocess.observation import (
    LightObservation,
    QueueObservation,
    proximity_ratio,
)
from app.postprocess.rules import (
    ALL_RULES,
    ANOMALY,
    INTRUSION,
    PERSON_COUNT,
    PROXIMITY,
    QUEUE_OVERFLOW,
    dedupe_key,
    evaluate,
    rule_by_id,
)
from app.postprocess.settings import TriggerSettings

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def observation(**overrides) -> LightObservation:
    base = dict(
        camera_id="camera-1",
        site_id="site-1",
        captured_at_utc=NOW,
        monotonic_ts=100.0,
        frame_width=100,
        frame_height=100,
        people_count=0,
    )
    base.update(overrides)
    return LightObservation(**base)


def rule_ids(signals) -> set[str]:
    return {signal.rule.rule_id for signal in signals}


def test_every_rule_is_registered_and_versioned():
    assert {rule.rule_id for rule in ALL_RULES} == {
        INTRUSION.rule_id,
        QUEUE_OVERFLOW.rule_id,
        PERSON_COUNT.rule_id,
        PROXIMITY.rule_id,
        ANOMALY.rule_id,
    }
    assert rule_by_id(INTRUSION.rule_id) is INTRUSION
    assert rule_by_id("rule.unknown") is None


def test_intrusion_fires_from_confirmed_event():
    events = (
        Event(
            event_id="e-1",
            event_type="restricted_area_confirmed",
            camera_id="camera-1",
            timestamp=100.0,
            track_id=7,
            zone_id="zone-restricted",
        ),
    )
    signals, _ = evaluate(
        observation(events=events, zones=("zone-restricted",)), TriggerSettings()
    )
    intrusion = [s for s in signals if s.rule is INTRUSION]
    assert len(intrusion) == 1
    assert intrusion[0].zone_id == "zone-restricted"
    assert intrusion[0].roi_id == "roi:zone:zone-restricted"


def test_intrusion_does_not_fire_on_plain_entry_event():
    events = (
        Event(
            event_id="e-1",
            event_type="restricted_area_entered",
            camera_id="camera-1",
            timestamp=100.0,
            track_id=7,
            zone_id="zone-restricted",
        ),
    )
    signals, _ = evaluate(observation(events=events), TriggerSettings())
    assert rule_ids(signals) == set()


def test_queue_overflow_respects_per_queue_threshold():
    settings = TriggerSettings(queue_overflow_threshold=5)
    below = observation(queues=(QueueObservation(queue_id="q-a", people=4),))
    above = observation(queues=(QueueObservation(queue_id="q-a", people=5),))
    assert rule_ids(evaluate(below, settings)[0]) == set()
    signals, _ = evaluate(above, settings)
    assert rule_ids(signals) == {QUEUE_OVERFLOW.rule_id}
    assert signals[0].zone_id == "q-a"


def test_queue_overflow_uses_observation_flag_without_threshold():
    signals, _ = evaluate(
        observation(queues=(QueueObservation(queue_id="q-a", people=3, overflow=True),)),
        TriggerSettings(),
    )
    assert rule_ids(signals) == {QUEUE_OVERFLOW.rule_id}


def test_person_count_threshold_is_inclusive():
    settings = TriggerSettings(people_count_threshold=8)
    assert rule_ids(evaluate(observation(people_count=7), settings)[0]) == set()
    signals, diagnostics = evaluate(observation(people_count=8), settings)
    assert rule_ids(signals) == {PERSON_COUNT.rule_id}
    assert diagnostics["people_count"] == 8.0


def test_proximity_ratio_counts_close_pairs():
    # 100x100 frame -> diagonal 141.42; 0.08 * diagonal = 11.3 px.
    points = ((0.0, 0.0), (5.0, 0.0), (60.0, 0.0))
    assert proximity_ratio(points, 100, 100, 0.08) == pytest.approx(1 / 3)
    assert proximity_ratio(points, 100, 100, 0.0) == 0.0
    assert proximity_ratio(((0.0, 0.0),), 100, 100, 0.08) == 0.0


def test_proximity_rule_fires_at_threshold():
    settings = TriggerSettings(
        proximity_ratio_threshold=0.35, proximity_distance_ratio=0.08
    )
    close = observation(foot_points=((0.0, 0.0), (5.0, 0.0), (6.0, 0.0)))
    far = observation(foot_points=((0.0, 0.0), (90.0, 0.0), (95.0, 0.0)))
    assert rule_ids(evaluate(close, settings)[0]) == {PROXIMITY.rule_id}
    assert rule_ids(evaluate(far, settings)[0]) == set()


def test_anomaly_flag_and_event_are_equivalent_and_configurable():
    settings = TriggerSettings()
    assert rule_ids(evaluate(observation(anomaly=True), settings)[0]) == {
        ANOMALY.rule_id
    }
    events = (
        Event(
            event_id="e-2",
            event_type="anomaly_flagged",
            camera_id="camera-1",
            timestamp=100.0,
        ),
    )
    assert rule_ids(evaluate(observation(events=events), settings)[0]) == {
        ANOMALY.rule_id
    }
    disabled = TriggerSettings(anomaly_enabled=False)
    assert rule_ids(evaluate(observation(anomaly=True), disabled)[0]) == set()


def test_dedupe_key_is_camera_rule_scope():
    assert dedupe_key("cam-1", "rule.a") == "cam-1|rule.a|camera"
    assert dedupe_key("cam-1", "rule.a", zone_id="z-1") == "cam-1|rule.a|zone:z-1"
    assert dedupe_key("cam-1", "rule.a", track_id=5) == "cam-1|rule.a|track:5"
    # Rule, camera, and zone all change the key: no cross-scope suppression.
    assert len(
        {
            dedupe_key("cam-1", "rule.a", zone_id="z-1"),
            dedupe_key("cam-1", "rule.a", zone_id="z-2"),
            dedupe_key("cam-2", "rule.a", zone_id="z-1"),
            dedupe_key("cam-1", "rule.b", zone_id="z-1"),
        }
    ) == 4


def test_large_point_sets_do_not_do_unbounded_work():
    points = tuple((float(i), 0.0) for i in range(200))
    assert proximity_ratio(points, 100, 100, 1.0) == 0.0
