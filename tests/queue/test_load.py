"""Small load test: exact drop count under concurrent producers."""

from __future__ import annotations

import threading

from app.queue.testing import make_envelope


def test_four_producers_cannot_exceed_max_depth(broker_factory, clock) -> None:
    broker = broker_factory({"q.rt.light": {"max_depth": 64}})
    producers, per_producer = 4, 25
    errors: list[BaseException] = []

    def produce(producer: int) -> None:
        try:
            for index in range(per_producer):
                result = broker.enqueue(
                    make_envelope(
                        "q.rt.light",
                        clock=clock,
                        frame_index=producer * per_producer + index,
                    )
                )
                assert result.accepted
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=produce, args=(index,)) for index in range(producers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    snapshot = broker.snapshot("q.rt.light")
    assert snapshot.depth == 64
    assert snapshot.enqueued_total == 100
    assert snapshot.dropped_total == {"queue_full_oldest": 36}
    assert snapshot.dropped_sum == 36

    delivered = 0
    while broker.dequeue(["q.rt.light"]) is not None:
        delivered += 1
    assert delivered == 64


def test_duplicate_key_is_released_after_delivery(broker_factory, clock) -> None:
    broker = broker_factory()
    first = make_envelope("q.vlm.incident", clock=clock, dedupe_key="camera-1:rule-7")
    duplicate = make_envelope(
        "q.vlm.incident", clock=clock, dedupe_key="camera-1:rule-7", frame_index=1
    )
    assert broker.enqueue(first).accepted
    assert broker.enqueue(duplicate).reason == "duplicate"
    item = broker.dequeue(["q.vlm.incident"])
    assert item is not None
    assert broker.enqueue(duplicate).accepted
