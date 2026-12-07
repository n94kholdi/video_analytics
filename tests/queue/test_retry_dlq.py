"""Bounded retry and poison-message tests."""

from __future__ import annotations

from app.queue.testing import make_envelope


def _deliver(broker, queue):
    item = broker.dequeue([queue])
    assert item is not None
    return item


def test_poison_message_reaches_dlq_after_bounded_retries(broker_factory, clock) -> None:
    broker = broker_factory()
    broker.enqueue(make_envelope("q.postprocess", clock=clock))

    for _ in range(3):
        item = _deliver(broker, "q.postprocess")
        broker.nack(item, "consumer_error")
    assert broker.snapshot("q.postprocess").retried_total == 3
    assert broker.depth("q.postprocess") == 1

    item = _deliver(broker, "q.postprocess")
    broker.nack(item, "consumer_error")

    snapshot = broker.snapshot("q.postprocess")
    assert snapshot.depth == 0
    assert snapshot.retried_total == 3
    assert snapshot.dlq_total == {"consumer_error": 1}
    entries = broker.dlq_entries("q.postprocess")
    assert len(entries) == 1
    assert entries[0].reason == "consumer_error"
    assert entries[0].attempts == 4
    # DLQ is terminal: nothing loops back into the queue.
    assert broker.dequeue(["q.postprocess"]) is None


def test_light_queue_has_no_retry(broker_factory, clock) -> None:
    broker = broker_factory()
    broker.enqueue(make_envelope("q.rt.light", clock=clock))
    item = _deliver(broker, "q.rt.light")
    broker.nack(item, "consumer_error")

    snapshot = broker.snapshot("q.rt.light")
    assert snapshot.retried_total == 0
    assert snapshot.dlq_depth == 0
    assert snapshot.dropped_total == {"nack_consumer_error": 1}
    assert broker.depth("q.rt.light") == 0


def test_expired_message_is_not_retried(broker_factory, clock) -> None:
    broker = broker_factory()
    broker.enqueue(make_envelope("q.postprocess", clock=clock, ttl_ms=1_000))
    item = _deliver(broker, "q.postprocess")
    clock.advance(2)
    broker.nack(item, "timeout")

    snapshot = broker.snapshot("q.postprocess")
    assert snapshot.retried_total == 0
    assert snapshot.expired_total == 1
    assert snapshot.dlq_depth == 0
    assert broker.depth("q.postprocess") == 0


def test_retry_evicts_oldest_when_oldest_policy_is_full(broker_factory, clock) -> None:
    broker = broker_factory({"q.sam.fruit": {"max_depth": 1}})
    broker.enqueue(make_envelope("q.sam.fruit", clock=clock, frame_index=0))
    item = _deliver(broker, "q.sam.fruit")
    broker.enqueue(make_envelope("q.sam.fruit", clock=clock, frame_index=1))
    broker.nack(item, "consumer_error")

    snapshot = broker.snapshot("q.sam.fruit")
    assert snapshot.retried_total == 1
    assert snapshot.dropped_total == {"retry_evict": 1}
    assert broker.depth("q.sam.fruit") == 1
    survivor = _deliver(broker, "q.sam.fruit")
    assert survivor.envelope.payload.frame_index == 0
    assert survivor.envelope.attempt == 1
