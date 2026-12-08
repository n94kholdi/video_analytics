"""Engine contracts: HIGH priority, global cap, evidence, and DLQ traceability."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.contracts.base import Priority
from app.core.models import Event
from app.postprocess.engine import INCIDENT_QUEUE, TriggerEngine
from app.postprocess.evidence import (
    CurrentSourceEvidence,
    EvidenceWindow,
    RingBufferEvidence,
    resolve_evidence_window,
)
from app.postprocess.observation import LightObservation, observation_from_metrics
from app.postprocess.rules import INTRUSION
from app.postprocess.settings import IncidentSettings, TriggerSettings
from app.queue.testing import FakeClock, make_envelope

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[2]


def crowd(camera_id: str, at: float, people: int = 12) -> LightObservation:
    return LightObservation(
        camera_id=camera_id,
        site_id="site-1",
        captured_at_utc=NOW,
        monotonic_ts=at,
        frame_width=100,
        frame_height=100,
        people_count=people,
    )


def intrusion(camera_id: str = "camera-1", zone: str = "zone-a") -> Event:
    return Event(
        event_id=f"event-{camera_id}-{zone}",
        event_type="restricted_area_confirmed",
        camera_id=camera_id,
        timestamp=100.0,
        zone_id=zone,
    )


def test_incident_job_is_high_priority_on_the_incident_queue(
    clock: FakeClock, broker, wall_clock
):
    engine = TriggerEngine(
        IncidentSettings(), broker, clock=clock, wall_clock=wall_clock
    )
    dispatch = engine.ingest(crowd("camera-1", 0.0)).fired[0]
    assert dispatch.envelope.queue == INCIDENT_QUEUE
    assert dispatch.envelope.meta.priority == Priority.INCIDENT
    assert dispatch.envelope.payload_kind == "trigger_event"
    assert dispatch.event.rule_id == "rule.crowd.people_count"
    assert dispatch.event.dedup_key == "camera-1|rule.crowd.people_count|camera"
    item = broker.dequeue([INCIDENT_QUEUE])
    assert item is not None
    assert item.envelope.meta.priority == 10


def test_global_cap_limits_jobs_per_minute(clock: FakeClock, broker, wall_clock):
    settings = IncidentSettings(trigger=TriggerSettings(global_jobs_per_minute=2))
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    outcomes = []
    for index in range(5):
        outcomes.append(
            engine.ingest_event(intrusion(camera_id=f"camera-{index}"))
        )
    fired = [outcome for outcome in outcomes if outcome.fired]
    capped = [outcome for outcome in outcomes if outcome.suppressed["global_cap"]]
    assert len(fired) == 2
    assert len(capped) == 3
    assert broker.depth(INCIDENT_QUEUE) == 2
    assert engine.metrics.snapshot()["suppressed_cap_total"] == 3


def test_global_cap_recovers_after_the_window(clock: FakeClock, broker, wall_clock):
    settings = IncidentSettings(trigger=TriggerSettings(global_jobs_per_minute=1))
    engine = TriggerEngine(settings, broker, clock=clock, wall_clock=wall_clock)
    assert len(engine.ingest_event(intrusion("camera-1", "z-1")).fired) == 1
    assert engine.ingest_event(intrusion("camera-2", "z-1")).fired == ()
    clock.advance(60.0)
    assert len(engine.ingest_event(intrusion("camera-3", "z-1")).fired) == 1


def test_evidence_prefers_ready_ring_buffer(clock: FakeClock, broker, wall_clock):
    ring = RingBufferEvidence(
        window_for=lambda camera_id, start, end, frames: EvidenceWindow(
            camera_id=camera_id,
            start_utc=start,
            end_utc=end,
            source_kind="ring_buffer",
            frames=frames,
            ready=True,
        )
    )
    current = CurrentSourceEvidence(stream_uri_for=lambda camera_id: "rtsp://cam/1")
    window = resolve_evidence_window(
        camera_id="camera-1", captured_at_utc=NOW, frames=8,
        ring_buffer=ring, current_source=current,
    )
    assert window is not None
    assert window.source_kind == "ring_buffer"
    assert window.ready is True


def test_evidence_falls_back_to_current_source_when_ring_buffer_missing(
    clock: FakeClock, broker, wall_clock
):
    empty_ring = RingBufferEvidence(window_for=lambda *args: None)
    current = CurrentSourceEvidence(stream_uri_for=lambda camera_id: "rtsp://cam/1")
    window = resolve_evidence_window(
        camera_id="camera-1", captured_at_utc=NOW, frames=8,
        ring_buffer=empty_ring, current_source=current,
    )
    assert window is not None
    assert window.source_kind == "current_source"
    assert window.ready is False
    assert window.stream_uri == "rtsp://cam/1"


def test_engine_attaches_current_source_evidence(clock: FakeClock, broker, wall_clock):
    engine = TriggerEngine(
        IncidentSettings(),
        broker,
        clock=clock,
        wall_clock=wall_clock,
        current_source=CurrentSourceEvidence(stream_uri_for=lambda camera_id: "rtsp://cam/1"),
    )
    dispatch = engine.ingest(crowd("camera-1", 0.0)).fired[0]
    assert dispatch.evidence is not None
    assert dispatch.evidence.source_kind == "current_source"
    assert dispatch.event.evidence == ()


def test_invalid_event_goes_to_dlq_with_trace_id(clock: FakeClock, broker, wall_clock):
    engine = TriggerEngine(
        IncidentSettings(), broker, clock=clock, wall_clock=wall_clock
    )
    bad = Event(
        event_id="trace-bad-1",
        event_type="restricted_area_confirmed",
        camera_id="",  # invalid: camera_id is mandatory
        timestamp=100.0,
        zone_id="zone-a",
    )
    assert engine.ingest_event(bad) is None
    dlq = broker.dlq_entries("q.postprocess")
    assert len(dlq) == 1
    assert dlq[0].reason == "rejected"
    assert dlq[0].envelope.meta.trace_id == "trace-bad-1"
    assert dlq[0].envelope.meta.camera_id == "unknown-camera"
    assert engine.metrics.snapshot()["invalid_dlq_total"] == 1


def test_incident_preempts_fruit(clock: FakeClock, broker, wall_clock):
    engine = TriggerEngine(
        IncidentSettings(trigger=TriggerSettings(global_jobs_per_minute=10)),
        broker,
        clock=clock,
        wall_clock=wall_clock,
    )
    for index in range(20):
        result = broker.enqueue(
            make_envelope(
                "q.vlm.fruit",
                specs=broker_specs(broker),
                clock=clock,
                camera_id=f"fruit-camera-{index}",
            )
        )
        assert result.accepted

    for index in range(5):
        assert len(engine.ingest_event(intrusion(f"incident-camera-{index}")).fired) == 1

    order = []
    while (item := broker.dequeue(["q.vlm.incident", "q.vlm.fruit"])) is not None:
        order.append(item.queue)
        broker.ack(item)
    assert order[:5] == [INCIDENT_QUEUE] * 5
    assert order[5:] == ["q.vlm.fruit"] * 20


def broker_specs(broker):
    names = ("q.rt.light", "q.sam.fruit", "q.vlm.incident", "q.vlm.fruit", "q.postprocess")
    return {name: broker.spec(name) for name in names}


def test_trigger_logic_is_absent_from_model_clients_and_frontend_runner():
    service = REPO / "app" / "insights" / "service.py"
    runner = (
        REPO.parent
        / "Tarebar-Smart-Monitoring-Platform"
        / "src"
        / "modules"
        / "fruit-sampling"
        / "runner.ts"
    )
    # S5 removed the frontend runner entirely; the thin route must stay clean too.
    assert not runner.exists(), "the Next.js fruit runner was removed in S5"
    thin_route = runner.parents[2] / "app" / "api" / "fruit-sampling" / "run" / "route.ts"
    for path in (service, thin_route):
        assert path.exists(), path
        text = path.read_text(encoding="utf-8")
        for forbidden in (
            "TriggerEngine",
            "q.vlm.incident",
            "dedupe_key",
            "cooldown_sec",
            "global_jobs_per_minute",
        ):
            assert forbidden not in text, f"{forbidden} leaked into {path.name}"


def test_metrics_adapter_reads_people_and_queues():
    observation = observation_from_metrics(
        {
            "current_people": 9,
            "queue_details": {"q-a": {"people": 6, "overflow_threshold": 5}},
            "foot_points": [[0.0, 0.0], [3.0, 0.0]],
        },
        camera_id="camera-1",
        site_id="site-1",
        captured_at_utc=NOW,
        monotonic_ts=5.0,
        events=(),
    )
    assert observation.people_count == 9
    assert observation.queues[0].queue_id == "q-a"
    assert observation.queues[0].threshold == 5
    assert len(observation.foot_points) == 2
