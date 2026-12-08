"""Chaos 3: fill the incident queue. Bounds, drops, and DLQ replay are exact.

The light queue must keep moving while the incident queue is full, and a poison
message must reach the durable DLQ and replay exactly once.
"""

from __future__ import annotations

from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.chaos._harness import (  # noqa: E402
    build_runtime,
    cleanup,
    emit,
    scrape,
    summary,
    workspace,
)

from app.queue.memory import InMemoryBroker  # noqa: E402
from app.queue.metrics import QueueMetricsRegistry  # noqa: E402
from app.queue.specs import default_specs  # noqa: E402
from app.queue.testing import FakeClock, make_envelope  # noqa: E402


def main_test() -> int:
    clock = FakeClock()
    specs = default_specs(environ={})
    specs["q.vlm.incident"] = specs["q.vlm.incident"].with_overrides(max_depth=8, ttl_ms=60_000)
    specs["q.rt.light"] = specs["q.rt.light"].with_overrides(max_depth=2, ttl_ms=400)
    registry = QueueMetricsRegistry()
    broker = InMemoryBroker(specs, registry=registry, clock=clock)

    accepted = 0
    rejected = 0
    for index in range(20):
        result = broker.enqueue(
            make_envelope("q.vlm.incident", specs=specs, clock=clock, frame_index=index)
        )
        if result.accepted:
            accepted += 1
        else:
            rejected += 1
    snapshot = broker.snapshot("q.vlm.incident")
    dropped = dict(snapshot.dropped_total)
    depth_after_fill = snapshot.depth
    oldest_after_fill = snapshot.oldest_age_ms

    light_ok = 0
    light_rejected = 0
    for index in range(10):
        result = broker.enqueue(
            make_envelope("q.rt.light", specs=specs, clock=clock, frame_index=index)
        )
        if not result.accepted:
            light_rejected += 1
            continue
        item = broker.dequeue(["q.rt.light"])
        broker.ack(item)
        light_ok += 1
        clock.advance(0.01)

    poison = make_envelope(
        "q.postprocess",
        specs=specs,
        clock=clock,
        attempt=specs["q.postprocess"].max_attempts,
    )
    broker.enqueue(poison)
    dequeued = broker.dequeue(["q.postprocess"])
    broker.nack(dequeued, "consumer_error")
    base = workspace("queue-full")
    runtime = build_runtime(base, clock=clock)
    captured = runtime.dlq.capture_broker(broker, ["q.postprocess"])
    record = runtime.dlq.inspect(limit=1)[0]
    delivered: list[dict] = []
    runtime.dlq.set_replay_sink(lambda payload: delivered.append(payload) or "accepted")
    first = runtime.dlq.replay(record.record_id)
    second = runtime.dlq.replay(record.record_id)
    text = scrape(runtime)
    observed = summary(text)
    queue_text = registry.render_prometheus()
    cleanup(base)

    payload = {
        "test": "queue_full",
        "summary": "The incident queue is filled past its bound. Depth stays capped, every drop is counted, the light queue still drains, and the poison message is captured and replayed once.",
        "incident_queue": {
            "max_depth": specs["q.vlm.incident"].max_depth,
            "accepted": accepted,
            "rejected": rejected,
            "depth_after_fill": depth_after_fill,
            "oldest_age_ms": oldest_after_fill,
            "dropped_total": dropped,
        },
        "light_queue": {"delivered": light_ok, "rejected": light_rejected},
        "dlq": {
            "captured": captured,
            "reason": record.reason,
            "attempts": record.attempts,
            "replayed": first.replayed,
            "second_replay_rejected": second.replayed is False,
            "second_replay_reason": second.reason,
            "delivered": len(delivered),
        },
        "metrics": observed,
        "queue_metrics_lines": len(queue_text.splitlines()),
        "gate": {
            "incident_depth_bounded": depth_after_fill <= specs["q.vlm.incident"].max_depth,
            "drops_counted_by_reason": dropped.get("queue_full_reject", 0) == rejected,
            "light_queue_unaffected": light_ok == 10 and light_rejected == 0,
            "poison_reached_durable_dlq": captured == 1,
            "replay_once_only": first.replayed and len(delivered) == 1 and second.replayed is False,
            "scrape_valid": bool(observed),
        },
    }
    return emit("queue_full", payload)


if __name__ == "__main__":
    raise SystemExit(main_test())
