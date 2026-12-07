#!/usr/bin/env python3
"""Fill a bounded queue and assert the exact drop and expiry counts.

Usage:
    python scripts/load/queue_fill_test.py --queue q.rt.light --depth 64 --producers 4

The clock is frozen during the fill so counts are exact, then advanced past the
queue TTL to prove expired messages are never consumed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.queue.memory import InMemoryBroker
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import QUEUE_NAMES, default_specs
from app.queue.testing import FakeClock, make_envelope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", choices=QUEUE_NAMES, default="q.rt.light")
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--producers", type=int, default=4)
    parser.add_argument("--total", type=int, default=None)
    parser.add_argument("--ttl-ms", type=int, default=None)
    args = parser.parse_args()

    if args.producers < 1:
        parser.error("--producers must be >= 1")
    specs = default_specs(environ={})
    spec = specs[args.queue]
    depth = args.depth if args.depth is not None else spec.max_depth
    if depth < 1:
        parser.error("--depth must be >= 1")
    overrides: dict[str, int] = {"max_depth": depth}
    if args.ttl_ms is not None:
        overrides["ttl_ms"] = args.ttl_ms
    specs[args.queue] = spec.with_overrides(**overrides)
    effective = specs[args.queue]
    total = args.total if args.total is not None else depth * 2
    if total < depth:
        parser.error("--total must be >= --depth")

    clock = FakeClock()
    registry = QueueMetricsRegistry()
    broker = InMemoryBroker(specs, registry=registry, clock=clock)
    errors: list[BaseException] = []

    def produce(producer: int, count: int) -> None:
        try:
            for index in range(count):
                clock_value = clock()
                envelope = make_envelope(
                    args.queue,
                    specs=specs,
                    clock=clock,
                    ttl_ms=effective.ttl_ms,
                    frame_index=producer * 1_000_000 + index,
                    enqueued_at_utc=datetime.fromtimestamp(clock_value, timezone.utc),
                )
                broker.enqueue(envelope)
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    started = time.perf_counter()
    threads: list[threading.Thread] = []
    base, remainder = divmod(total, args.producers)
    for producer in range(args.producers):
        count = base + (1 if producer < remainder else 0)
        thread = threading.Thread(target=produce, args=(producer, count))
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
    elapsed_ms = (time.perf_counter() - started) * 1000
    if errors:
        print(json.dumps({"status": "error", "errors": [repr(exc) for exc in errors]}))
        return 2

    filled = broker.snapshot(args.queue)
    expected_overflow = total - depth
    if effective.drop_policy in {"oldest", "dlq"}:
        drop_ok = filled.depth == depth and filled.dropped_sum == expected_overflow
    else:
        drop_ok = (
            filled.depth == depth
            and filled.dropped_total.get("queue_full_reject") == expected_overflow
        )
    if not drop_ok:
        print(json.dumps({"status": "fail", "stage": "fill", "snapshot": _dump(filled)}))
        return 1

    clock.advance(effective.ttl_ms / 1000.0 + 1.0)
    drained = broker.dequeue([args.queue])
    after = broker.snapshot(args.queue)
    expiry_ok = drained is None and after.depth == 0 and after.expired_total == depth

    payload = {
        "status": "pass" if expiry_ok else "fail",
        "queue": args.queue,
        "drop_policy": effective.drop_policy,
        "max_depth": depth,
        "ttl_ms": effective.ttl_ms,
        "producers": args.producers,
        "produced": total,
        "fill_elapsed_ms": round(elapsed_ms, 3),
        "fill_snapshot": _dump(filled),
        "after_expiry_snapshot": _dump(after),
        "expired_consumed": drained is not None,
        "prometheus": registry.render_prometheus(),
    }
    print(json.dumps(payload, indent=2))
    return 0 if expiry_ok else 1


def _dump(snapshot) -> dict[str, object]:
    return {
        "depth": snapshot.depth,
        "oldest_age_ms": snapshot.oldest_age_ms,
        "enqueued_total": snapshot.enqueued_total,
        "consumed_total": snapshot.consumed_total,
        "expired_total": snapshot.expired_total,
        "retried_total": snapshot.retried_total,
        "dropped_total": dict(snapshot.dropped_total),
        "dlq_total": dict(snapshot.dlq_total),
        "dlq_depth": snapshot.dlq_depth,
    }


if __name__ == "__main__":
    raise SystemExit(main())
