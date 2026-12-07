#!/usr/bin/env python3
"""Prove that a high-priority queue passes a low-priority queue.

Usage:
    python scripts/load/queue_priority_test.py --high q.vlm.incident --low q.vlm.fruit
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.queue.memory import InMemoryBroker
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import QUEUE_NAMES, default_specs
from app.queue.testing import FakeClock, make_envelope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high", choices=QUEUE_NAMES, default="q.vlm.incident")
    parser.add_argument("--low", choices=QUEUE_NAMES, default="q.vlm.fruit")
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.high == args.low:
        parser.error("--high and --low must differ")
    if args.count < 1:
        parser.error("--count must be >= 1")

    specs = default_specs(environ={})
    if specs[args.high].priority >= specs[args.low].priority:
        parser.error("--high queue must have a numerically lower priority than --low")

    clock = FakeClock()
    registry = QueueMetricsRegistry()
    broker = InMemoryBroker(specs, registry=registry, clock=clock)
    stamp = datetime.fromtimestamp(clock(), timezone.utc)
    for index in range(args.count):
        broker.enqueue(
            make_envelope(args.low, specs=specs, clock=clock, frame_index=index,
                          enqueued_at_utc=stamp)
        )
    for index in range(args.count):
        broker.enqueue(
            make_envelope(args.high, specs=specs, clock=clock, frame_index=index,
                          enqueued_at_utc=stamp)
        )

    order: list[str] = []
    while True:
        item = broker.dequeue([args.high, args.low])
        if item is None:
            break
        order.append(item.queue)

    high_first = order[: args.count] == [args.high] * args.count

    # Aging check: a low-priority message older than the grace window must not
    # starve behind a same-effective-priority high message.
    aged = InMemoryBroker(specs, registry=QueueMetricsRegistry(), clock=clock)
    aged.enqueue(
        make_envelope(args.low, specs=specs, clock=clock, frame_index=999,
                      enqueued_at_utc=datetime.fromtimestamp(clock(), timezone.utc))
    )
    clock.advance(460)
    aged.enqueue(
        make_envelope(args.high, specs=specs, clock=clock, frame_index=1000,
                      enqueued_at_utc=datetime.fromtimestamp(clock(), timezone.utc))
    )
    aged_first = aged.dequeue([args.high, args.low])
    aging_ok = aged_first is not None and aged_first.queue == args.low

    payload = {
        "status": "pass" if high_first and aging_ok else "fail",
        "high": args.high,
        "low": args.low,
        "count_each": args.count,
        "delivery_order": order,
        "high_delivered_first": high_first,
        "aged_low_delivered_first": aging_ok,
        "aged_first_queue": None if aged_first is None else aged_first.queue,
    }
    print(json.dumps(payload, indent=2))
    return 0 if high_first and aging_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
