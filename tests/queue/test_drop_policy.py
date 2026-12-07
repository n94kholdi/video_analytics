"""Exact drop-policy behaviour: oldest, expired, and dlq."""

from __future__ import annotations

from app.queue.testing import make_envelope


def test_oldest_evicts_oldest_and_keeps_newest(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.fruit": {"max_depth": 3}})
    envelopes = [
        make_envelope("q.vlm.fruit", clock=clock, frame_index=index)
        for index in range(5)
    ]
    for envelope in envelopes:
        assert broker.enqueue(envelope).accepted

    snapshot = broker.snapshot("q.vlm.fruit")
    assert snapshot.depth == 3
    assert snapshot.max_depth == 3
    assert snapshot.dropped_total == {"queue_full_oldest": 2}
    assert snapshot.enqueued_total == 5
    assert snapshot.consumed_total == 0

    delivered = [broker.dequeue(["q.vlm.fruit"]) for _ in range(3)]
    assert [item.envelope.payload.frame_index for item in delivered if item] == [2, 3, 4]
    assert broker.dequeue(["q.vlm.fruit"]) is None


def test_expired_policy_purges_then_rejects_new(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.incident": {"max_depth": 2}})
    for index in range(2):
        assert broker.enqueue(
            make_envelope("q.vlm.incident", clock=clock, frame_index=index)
        ).accepted

    rejected = broker.enqueue(make_envelope("q.vlm.incident", clock=clock, frame_index=2))
    assert rejected.accepted is False
    assert rejected.reason == "queue_full"
    assert broker.depth("q.vlm.incident") == 2
    assert broker.snapshot("q.vlm.incident").dropped_total == {"queue_full_reject": 1}

    clock.advance(61)
    assert broker.dequeue(["q.vlm.incident"]) is None
    snapshot = broker.snapshot("q.vlm.incident")
    assert snapshot.depth == 0
    assert snapshot.expired_total == 2
    assert snapshot.consumed_total == 0

    fresh = make_envelope("q.vlm.incident", clock=clock, frame_index=3)
    assert broker.enqueue(fresh).accepted
    item = broker.dequeue(["q.vlm.incident"])
    assert item is not None
    assert item.envelope.payload.frame_index == 3


def test_dlq_policy_moves_oldest_to_dlq_when_full(broker_factory, clock) -> None:
    broker = broker_factory({"q.postprocess": {"max_depth": 2}})
    for index in range(3):
        broker.enqueue(make_envelope("q.postprocess", clock=clock, frame_index=index))

    snapshot = broker.snapshot("q.postprocess")
    assert snapshot.depth == 2
    assert snapshot.dropped_total == {"queue_full": 1}
    assert snapshot.dlq_total == {"queue_full": 1}
    assert snapshot.dlq_depth == 1

    entries = broker.dlq_entries("q.postprocess")
    assert entries[0].reason == "queue_full"
    assert entries[0].envelope.payload.frame_index == 0

    item = broker.dequeue(["q.postprocess"])
    assert item is not None
    assert item.envelope.payload.frame_index == 1
