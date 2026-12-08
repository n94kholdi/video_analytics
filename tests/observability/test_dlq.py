"""Durable DLQ: capture, inspect, bounded growth, and one-shot replay."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pytest

from app.observability.dlq import (
    DlqReplayError,
    DlqService,
    JsonlDlqStore,
    record_id_for,
)
from app.observability.registry import MetricsRegistry
from app.queue.memory import InMemoryBroker
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import default_specs
from app.queue.testing import FakeClock, make_envelope

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def store(tmp_path: Path, **kwargs) -> JsonlDlqStore:
    return JsonlDlqStore(tmp_path / "dlq.jsonl", **kwargs)


def capture(service: DlqService) -> str:
    envelope = make_envelope("q.postprocess", clock=lambda: NOW.timestamp())
    service.capture_mapping(
        queue="q.postprocess",
        reason="consumer_error",
        attempts=3,
        failed_at_utc=NOW,
        envelope=envelope.model_dump(mode="json"),
    )
    return record_id_for(
        "q.postprocess", envelope.meta.message_id, 3, NOW.isoformat()
    )


def test_capture_is_idempotent_and_durable(tmp_path: Path) -> None:
    service = DlqService(store(tmp_path))
    envelope = make_envelope("q.postprocess", clock=lambda: NOW.timestamp())
    payload = envelope.model_dump(mode="json")

    def capture_once() -> bool:
        return service.capture_mapping(
            queue="q.postprocess",
            reason="consumer_error",
            attempts=3,
            failed_at_utc=NOW,
            envelope=payload,
        )

    assert capture_once() is True
    assert capture_once() is False
    record_id = record_id_for(
        "q.postprocess", envelope.meta.message_id, 3, NOW.isoformat()
    )
    assert len(service.inspect(limit=10)) == 1
    reopened = DlqService(store(tmp_path))
    assert reopened.store.get(record_id) is not None
    assert reopened.store.get(record_id).reason == "consumer_error"



def test_inspect_filters_queue_reason_and_replayed(tmp_path: Path) -> None:
    service = DlqService(store(tmp_path))
    first = capture(service)
    envelope = make_envelope("q.vlm.incident", clock=lambda: NOW.timestamp())
    service.capture_mapping(
        queue="q.vlm.incident",
        reason="expired",
        attempts=1,
        failed_at_utc=NOW,
        envelope=envelope.model_dump(mode="json"),
    )
    assert len(service.inspect(limit=10, queue="q.postprocess")) == 1
    assert len(service.inspect(limit=10, reason="expired")) == 1
    service.set_replay_sink(lambda payload: "accepted")
    assert service.replay(first).replayed is True
    assert len(service.inspect(limit=10, queue="q.postprocess")) == 0
    assert len(service.inspect(limit=10, queue="q.postprocess", include_replayed=True)) == 1


def test_replay_is_one_shot_unless_forced(tmp_path: Path) -> None:
    service = DlqService(store(tmp_path))
    record_id = capture(service)
    delivered: list[dict] = []
    service.set_replay_sink(lambda payload: delivered.append(payload) or "accepted")
    first = service.replay(record_id)
    assert first.replayed is True
    assert len(delivered) == 1
    second = service.replay(record_id)
    assert second.replayed is False
    assert second.reason == "already_replayed"
    assert len(delivered) == 1
    forced = service.replay(record_id, force=True)
    assert forced.replayed is True
    assert forced.record.replay_count == 2


def test_replay_without_sink_reports_unavailable(tmp_path: Path) -> None:
    service = DlqService(store(tmp_path))
    record_id = capture(service)
    outcome = service.replay(record_id)
    assert outcome.replayed is False
    assert outcome.reason == "sink_unavailable"
    assert service.summary()["replay_available"] is False


def test_poison_envelope_is_never_replayed(tmp_path: Path) -> None:
    service = DlqService(store(tmp_path))
    service.capture_mapping(
        queue="q.postprocess",
        reason="invalid",
        attempts=3,
        failed_at_utc=NOW,
        envelope={"queue": "q.postprocess", "meta": {}, "payload": {}},
    )
    record = service.inspect(limit=1)[0]
    service.set_replay_sink(lambda payload: "accepted")
    with pytest.raises(DlqReplayError):
        service.replay(record.record_id)


def test_sink_failure_is_counted_and_not_marked(tmp_path: Path) -> None:
    registry = MetricsRegistry()
    service = DlqService(store(tmp_path), registry=registry)
    record_id = capture(service)

    def failing_sink(payload):
        raise RuntimeError("broker down")

    service.set_replay_sink(failing_sink)
    with pytest.raises(DlqReplayError):
        service.replay(record_id)
    assert service.store.get(record_id).replayed_at_utc is None
    assert registry.get("video_dlq_replay_failed_total", {"queue": "q.postprocess"}) == 1


def test_store_caps_records_and_keeps_newest(tmp_path: Path) -> None:
    bounded = store(tmp_path, max_records=2, max_bytes=1_000_000)
    service = DlqService(bounded)
    for index in range(4):
        envelope = make_envelope(
            "q.postprocess",
            clock=lambda: NOW.timestamp(),
            message_id=str(uuid4()),
        )
        service.capture_mapping(
            queue="q.postprocess",
            reason="consumer_error",
            attempts=3,
            failed_at_utc=NOW,
            envelope=envelope.model_dump(mode="json"),
        )
    assert len(service.inspect(limit=10)) == 2
    assert bounded.summary()["evicted_total"] == 2


def test_partial_last_line_from_a_kill_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "dlq.jsonl"
    bounded = JsonlDlqStore(path)
    service = DlqService(bounded)
    capture(service)
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"record_id": "broken"')
    reopened = JsonlDlqStore(path)
    assert len(DlqService(reopened).inspect(limit=10)) == 1


def test_capture_from_broker_dlq_has_reason_and_attempts(tmp_path: Path) -> None:
    clock = FakeClock()
    specs = default_specs(environ={})
    broker = InMemoryBroker(
        specs, registry=QueueMetricsRegistry(), clock=clock
    )
    envelope = make_envelope(
        "q.postprocess", specs=specs, clock=clock, attempt=specs["q.postprocess"].max_attempts
    )
    item = broker.enqueue(envelope)
    assert item.accepted is True
    dequeued = broker.dequeue(["q.postprocess"])
    broker.nack(dequeued, "consumer_error")
    service = DlqService(store(tmp_path))
    assert service.capture_broker(broker, ["q.postprocess"]) == 1
    record = service.inspect(limit=1)[0]
    assert record.reason == "consumer_error"
    assert record.attempts == 4
    assert record.trace_id == envelope.meta.trace_id
    assert json.loads(json.dumps(record.to_json()))["camera_id"] == "camera-1"
