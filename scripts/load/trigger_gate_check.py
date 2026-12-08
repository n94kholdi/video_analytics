"""S4 gate check: one assert per bullet in ACCEPTANCE.md.

Usage:
    python scripts/load/trigger_gate_check.py

Exit code 0 means every S4 gate bullet passed. Prints one PASS/FAIL line per
bullet with the measured value, so the output can be stored as evidence.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.models import Event  # noqa: E402
from app.postprocess.engine import TriggerEngine  # noqa: E402
from app.postprocess.observation import LightObservation  # noqa: E402
from app.postprocess.rules import (  # noqa: E402
    INTRUSION,
    PERSON_COUNT,
    dedupe_key,
)
from app.postprocess.settings import (  # noqa: E402
    IncidentSettings,
    PeriodicSettings,
    TriggerSettings,
)
from app.queue import InMemoryBroker  # noqa: E402
from app.queue.testing import FakeClock, make_envelope  # noqa: E402

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
WALL = lambda clock: (lambda: datetime.fromtimestamp(clock(), timezone.utc))  # noqa: E731
RESULTS: list[dict[str, object]] = []


def record(bullet: str, passed: bool, detail: object) -> None:
    RESULTS.append({"bullet": bullet, "pass": bool(passed), "detail": detail})
    print(f"{'PASS' if passed else 'FAIL'}  {bullet}  {json.dumps(detail, default=str)}")


def engine_for(settings: IncidentSettings, clock: FakeClock, broker: InMemoryBroker):
    return TriggerEngine(settings, broker, clock=clock, wall_clock=WALL(clock))


def drained(broker: InMemoryBroker, queue: str = "q.vlm.incident") -> int:
    count = 0
    while (item := broker.dequeue([queue])) is not None:
        broker.ack(item)
        count += 1
    return count


def crowd(seconds: float, people: int) -> LightObservation:
    return LightObservation(
        camera_id="camera-1",
        site_id="site-1",
        captured_at_utc=NOW,
        monotonic_ts=seconds,
        frame_width=1920,
        frame_height=1080,
        people_count=people,
    )


def intrusion_event(index: int = 0, camera_id: str = "camera-1", zone: str = "zone-a", event_id: str | None = None) -> Event:
    return Event(
        event_id=event_id or f"event-{index}",
        event_type="restricted_area_confirmed",
        camera_id=camera_id,
        timestamp=datetime.now(timezone.utc).timestamp(),
        track_id=index % 5,
        zone_id=zone,
    )


def bullet_cooldown() -> None:
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    engine = engine_for(
        IncidentSettings(
            trigger=TriggerSettings(rule_cooldown_seconds={INTRUSION.rule_id: 300.0})
        ),
        clock,
        broker,
    )
    fired = 0
    for index in range(1000):
        outcome = engine.ingest_event(intrusion_event(index))
        fired += len(outcome.fired) if outcome else 0
    record(
        "duplicate triggers not consumed during cooldown",
        fired == 1 and broker.depth("q.vlm.incident") == 1,
        {"events": 1000, "fired": fired, "queue_depth": broker.depth("q.vlm.incident")},
    )


def bullet_cadence() -> None:
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    settings = IncidentSettings(
        periodic=PeriodicSettings(interval_seconds=120.0),
        trigger=TriggerSettings(repeat_seconds=30.0, clear_after_seconds=60.0),
    )
    engine = engine_for(settings, clock, broker)
    fires: list[float] = []
    start = clock.value
    for second in range(0, 601):
        outcome = engine.ingest(crowd(float(second), 12 if second < 300 else 0))
        if outcome.fired:
            fires.append(clock.value - start)
        drained(broker)
        clock.advance(1.0)
    gaps = [round(b - a, 3) for a, b in zip(fires, fires[1:])]
    periodic = []
    moment = start
    for _ in range(6):
        due = engine.periodic_due("camera-1", now=moment)
        periodic.append(round(due - moment, 3))
        moment = due
    first_gap, steady_gaps = periodic[0], periodic[1:]
    ok = (
        fires == [float(x) for x in range(0, 300, 30)]
        and all(abs(gap - 30.0) < 1e-9 for gap in gaps)
        # First slot aligns to the camera phase, so it may be up to one
        # interval late. Every later gap must be one interval plus jitter.
        and 0 < first_gap <= 240.0
        and all(120.0 * 0.8 <= gap <= 132.0 for gap in steady_gaps)
        and engine.gate.is_active("camera-1") is False
    )
    record(
        "periodic 120s and trigger 30s until clear",
        ok,
        {
            "trigger_fires": fires,
            "trigger_gaps": gaps,
            "periodic_first_gap": first_gap,
            "periodic_steady_gaps": steady_gaps,
            "stopped_after_clear": engine.gate.is_active("camera-1") is False,
        },
    )


def bullet_disable() -> None:
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    engine = engine_for(
        IncidentSettings(trigger=TriggerSettings(enabled=False)), clock, broker
    )
    for second in range(300):
        engine.ingest(crowd(float(second), 50))
    counters = engine.metrics.snapshot()
    record(
        "disabling trigger stops the load",
        broker.depth("q.vlm.incident") == 0 and counters["trigger_disabled_total"] == 300,
        {
            "passes": 300,
            "queue_depth": broker.depth("q.vlm.incident"),
            "trigger_disabled_total": counters["trigger_disabled_total"],
        },
    )


def bullet_dedupe_key() -> None:
    keys = {
        "camera": dedupe_key("camera-1", PERSON_COUNT.rule_id),
        "zone": dedupe_key("camera-1", INTRUSION.rule_id, zone_id="zone-a"),
        "track": dedupe_key("camera-1", INTRUSION.rule_id, track_id=7),
    }
    record(
        "dedupe key is camera_id + rule_id + zone/track",
        keys
        == {
            "camera": f"camera-1|{PERSON_COUNT.rule_id}|camera",
            "zone": f"camera-1|{INTRUSION.rule_id}|zone:zone-a",
            "track": f"camera-1|{INTRUSION.rule_id}|track:7",
        },
        keys,
    )


def bullet_priority() -> None:
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    engine = engine_for(
        IncidentSettings(trigger=TriggerSettings(global_jobs_per_minute=10)),
        clock,
        broker,
    )
    specs = {
        name: broker.spec(name)
        for name in (
            "q.rt.light",
            "q.sam.fruit",
            "q.vlm.incident",
            "q.vlm.fruit",
            "q.postprocess",
        )
    }
    for index in range(20):
        broker.enqueue(
            make_envelope(
                "q.vlm.fruit",
                specs=specs,
                clock=clock,
                camera_id=f"fruit-camera-{index}",
            )
        )
    enqueued_at = {}
    for index in range(5):
        event = intrusion_event(index, camera_id=f"monitor-camera-{index}")
        outcome = engine.ingest_event(event)
        if outcome and outcome.fired:
            enqueued_at[f"monitor-camera-{index}"] = clock.value
    order = []
    start = clock.value
    incident_dequeue = []
    while (item := broker.dequeue(["q.vlm.incident", "q.vlm.fruit"])) is not None:
        order.append(item.queue)
        if item.queue == "q.vlm.incident":
            incident_dequeue.append(round((clock.value - start) * 1000.0, 3))
        broker.ack(item)
    ok = order[:5] == ["q.vlm.incident"] * 5 and order[5:] == ["q.vlm.fruit"] * 20
    record(
        "incident preempts fruit",
        ok,
        {
            "incident_enqueued": len(enqueued_at),
            "order_head": order[:7],
            "incident_queue_wait_ms": incident_dequeue,
            "vlm_start_ms": "not measured: VLM consumer is S6",
        },
    )


def bullet_no_leak() -> None:
    paths = {
        "insights/service.py": ROOT / "app" / "insights" / "service.py",
        "fruit-sampling/runner.ts": ROOT.parent
        / "Tarebar-Smart-Monitoring-Platform"
        / "src"
        / "modules"
        / "fruit-sampling"
        / "runner.ts",
    }
    tokens = (
        "TriggerEngine",
        "q.vlm.incident",
        "dedupe_key",
        "cooldown_sec",
        "global_jobs_per_minute",
    )
    found: dict[str, list[str]] = {}
    for label, path in paths.items():
        text = path.read_text(encoding="utf-8")
        hits = [token for token in tokens if token in text]
        if hits:
            found[label] = hits
    record(
        "trigger logic absent from insights service and fruit runner",
        not found and all(path.exists() for path in paths.values()),
        found or "no matches",
    )


def bullet_dlq() -> None:
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    engine = engine_for(IncidentSettings(), clock, broker)
    bad = Event(
        event_id="trace-lost-001",
        event_type="restricted_area_confirmed",
        camera_id="",
        timestamp=1_700_000_000.0,
        zone_id="zone-a",
    )
    result = engine.ingest_event(bad)
    entries = broker.dlq_entries("q.postprocess")
    ok = (
        result is None
        and len(entries) == 1
        and entries[0].reason == "rejected"
        and entries[0].envelope.meta.trace_id == "trace-lost-001"
    )
    record(
        "invalid events go to DLQ and stay traceable",
        ok,
        {
            "dlq_entries": len(entries),
            "reason": entries[0].reason if entries else None,
            "trace_id": entries[0].envelope.meta.trace_id if entries else None,
        },
    )


def main() -> int:
    for bullet in (
        bullet_cooldown,
        bullet_cadence,
        bullet_disable,
        bullet_dedupe_key,
        bullet_priority,
        bullet_no_leak,
        bullet_dlq,
    ):
        bullet()
    passed = all(item["pass"] for item in RESULTS)
    print(json.dumps({"gate": "S4", "pass": passed, "bullets": RESULTS}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
