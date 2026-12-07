"""Priority tests: incident passes fruit, FIFO holds, aging prevents starvation."""

from __future__ import annotations

from app.queue.testing import make_envelope


def test_high_priority_passes_low_priority(broker_factory, clock) -> None:
    broker = broker_factory()
    for index in range(5):
        broker.enqueue(make_envelope("q.vlm.fruit", clock=clock, frame_index=100 + index))
    for index in range(5):
        broker.enqueue(make_envelope("q.vlm.incident", clock=clock, frame_index=index))

    order = []
    for _ in range(10):
        item = broker.dequeue(["q.vlm.incident", "q.vlm.fruit"])
        assert item is not None
        order.append(item.queue)

    assert order == ["q.vlm.incident"] * 5 + ["q.vlm.fruit"] * 5


def test_same_queue_is_fifo(broker_factory, clock) -> None:
    broker = broker_factory()
    for index in range(4):
        broker.enqueue(make_envelope("q.sam.fruit", clock=clock, frame_index=index))
    delivered = [broker.dequeue(["q.sam.fruit"]) for _ in range(4)]
    assert [item.envelope.payload.frame_index for item in delivered if item] == [0, 1, 2, 3]


def test_aging_lets_low_priority_run_before_equal_high_priority(broker_factory, clock) -> None:
    broker = broker_factory()
    low = make_envelope("q.vlm.fruit", clock=clock, frame_index=1)
    assert broker.enqueue(low).accepted
    # 60s grace + 40 aging steps of 10s drops fruit priority 50 -> 10.
    clock.advance(460)
    high = make_envelope("q.vlm.incident", clock=clock, frame_index=2)
    assert broker.enqueue(high).accepted

    first = broker.dequeue(["q.vlm.incident", "q.vlm.fruit"])
    assert first is not None
    assert first.queue == "q.vlm.fruit"
    assert first.envelope.payload.frame_index == 1


def test_aged_low_priority_is_not_older_than_its_ttl(broker_factory, clock) -> None:
    broker = broker_factory({"q.vlm.fruit": {"max_depth": 2}})
    for index in range(2):
        broker.enqueue(make_envelope("q.vlm.fruit", clock=clock, frame_index=index))
    clock.advance(901)
    assert broker.dequeue(["q.vlm.fruit"]) is None
    assert broker.snapshot("q.vlm.fruit").expired_total == 2
