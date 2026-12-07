"""Metrics tests: required counters exist, labels stay bounded, export is scrapeable."""

from __future__ import annotations

from app.queue.testing import make_envelope


def test_counters_cover_every_required_metric(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.incident": {"max_depth": 2}})
    broker.enqueue(make_envelope("q.vlm.incident", clock=clock, dedupe_key="cam:rule"))
    broker.enqueue(make_envelope("q.vlm.incident", clock=clock, dedupe_key="cam:rule"))
    broker.enqueue(make_envelope("q.vlm.incident", clock=clock, frame_index=1))
    broker.enqueue(make_envelope("q.vlm.incident", clock=clock, frame_index=2))

    snapshot = broker.snapshot("q.vlm.incident")
    assert snapshot.depth == 2
    assert snapshot.max_depth == 2
    assert snapshot.oldest_age_ms == 0
    assert snapshot.enqueued_total == 2
    assert snapshot.deduped_total == 1
    assert snapshot.dropped_total == {"queue_full_reject": 1}

    item = broker.dequeue(["q.vlm.incident"])
    assert item is not None
    broker.nack(item, "consumer_error")
    snapshot = broker.snapshot("q.vlm.incident")
    assert snapshot.consumed_total == 1
    assert snapshot.retried_total == 1


def test_oldest_age_tracks_head_message(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.incident": {"ttl_ms": 60_000}})
    broker.enqueue(make_envelope("q.vlm.incident", clock=clock))
    clock.advance(12.5)
    assert broker.snapshot("q.vlm.incident").oldest_age_ms == 12_500


def test_prometheus_export_contains_required_series(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.fruit": {"max_depth": 2}})
    for index in range(3):
        broker.enqueue(make_envelope("q.vlm.fruit", clock=clock, frame_index=index))
    text = broker.registry.render_prometheus()

    for metric in (
        "video_queue_depth",
        "video_queue_oldest_age_ms",
        "video_queue_enqueued_total",
        "video_queue_dropped_total",
        "video_queue_expired_total",
        "video_queue_retried_total",
        "video_queue_dlq_total",
    ):
        assert metric in text
    assert 'video_queue_depth{queue="q.vlm.fruit"} 2' in text
    assert (
        'video_queue_dropped_total{queue="q.vlm.fruit",reason="queue_full_oldest"} 1'
        in text
    )


def test_unknown_nack_reason_is_bounded(broker_factory, clock) -> None:
    broker = broker_factory()
    broker.enqueue(make_envelope("q.postprocess", clock=clock))
    for _ in range(4):
        item = broker.dequeue(["q.postprocess"])
        assert item is not None
        broker.nack(item, "some_random_reason")
    snapshot = broker.snapshot("q.postprocess")
    assert set(snapshot.dlq_total) == {"other"}
