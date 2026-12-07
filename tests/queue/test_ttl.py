"""TTL tests: expired messages are dropped, never delivered late."""

from __future__ import annotations

from datetime import datetime, timezone

from app.queue.testing import make_envelope


def test_expired_message_is_not_consumed(broker_factory, clock) -> None:
    broker = broker_factory()
    short = make_envelope("q.postprocess", clock=clock, ttl_ms=1_000, frame_index=0)
    long = make_envelope("q.postprocess", clock=clock, ttl_ms=300_000, frame_index=1)
    assert broker.enqueue(short).accepted
    assert broker.enqueue(long).accepted

    clock.advance(2)
    item = broker.dequeue(["q.postprocess"])
    assert item is not None
    assert item.envelope.payload.frame_index == 1
    assert broker.snapshot("q.postprocess").expired_total == 1


def test_expired_at_enqueue_is_rejected(broker_factory, clock) -> None:
    broker = broker_factory()
    clock.advance(10)
    stale = make_envelope(
        "q.postprocess",
        clock=clock,
        ttl_ms=1_000,
        enqueued_at_utc=datetime.fromtimestamp(clock.value - 5, timezone.utc),
    )
    result = broker.enqueue(stale)
    assert result.accepted is False
    assert result.reason == "expired"
    assert broker.snapshot("q.postprocess").expired_total == 1


def test_queue_ttl_caps_message_ttl(broker_factory, clock) -> None:
    broker = broker_factory({"q.rt.light": {"ttl_ms": 100}})
    envelope = make_envelope("q.rt.light", clock=clock, ttl_ms=60_000)
    assert broker.enqueue(envelope).accepted
    clock.advance(0.2)
    assert broker.dequeue(["q.rt.light"]) is None
    assert broker.snapshot("q.rt.light").expired_total == 1
