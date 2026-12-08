"""Priority load check: incident preempts fruit on a shared broker.

Usage:
    python scripts/load/priority_incident_test.py --fruit-jobs 20 --incident-jobs 5
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.models import Event  # noqa: E402
from app.postprocess.engine import TriggerEngine  # noqa: E402
from app.postprocess.settings import IncidentSettings, TriggerSettings  # noqa: E402
from app.queue import InMemoryBroker  # noqa: E402
from app.queue.testing import FakeClock, make_envelope  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fruit-jobs", type=int, default=20)
    parser.add_argument("--incident-jobs", type=int, default=5)
    parser.add_argument("--json-out", type=pathlib.Path)
    args = parser.parse_args()

    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    settings = IncidentSettings(
        trigger=TriggerSettings(global_jobs_per_minute=args.incident_jobs + 5)
    )
    engine = TriggerEngine(
        settings,
        broker,
        clock=clock,
        wall_clock=lambda: datetime.fromtimestamp(clock(), timezone.utc),
    )
    specs = {
        name: broker.spec(name)
        for name in (
            "q.rt.light",
            "q.sam.fruit",
            "q.vlm.incident",
            "q.vlm.fruit",
            "q.postprocess",
        )
    }

    for index in range(args.fruit_jobs):
        broker.enqueue(
            make_envelope(
                "q.vlm.fruit",
                specs=specs,
                clock=clock,
                camera_id=f"fruit-camera-{index}",
            )
        )

    incident_enqueued = 0
    for index in range(args.incident_jobs):
        event = Event(
            event_id=f"incident-{index}",
            event_type="restricted_area_confirmed",
            camera_id=f"monitor-camera-{index}",
            timestamp=datetime.now(timezone.utc).timestamp(),
            zone_id="zone-restricted",
        )
        outcome = engine.ingest_event(event)
        incident_enqueued += len(outcome.fired) if outcome else 0

    order: list[str] = []
    incident_wait_ms: list[float] = []
    started_at = clock.value
    while (item := broker.dequeue(["q.vlm.incident", "q.vlm.fruit"])) is not None:
        order.append(item.queue)
        if item.queue == "q.vlm.incident":
            incident_wait_ms.append(round((clock.value - started_at) * 1000.0, 3))
        broker.ack(item)

    first_fruit = order.index("q.vlm.fruit") if "q.vlm.fruit" in order else len(order)
    report = {
        "fruit_jobs": args.fruit_jobs,
        "incident_jobs": args.incident_jobs,
        "incident_enqueued": incident_enqueued,
        "order_head": order[: args.incident_jobs + 2],
        "incident_before_first_fruit": first_fruit == args.incident_jobs,
        "incident_dequeued_first": order[: args.incident_jobs]
        == ["q.vlm.incident"] * args.incident_jobs,
        "incident_wait_ms": incident_wait_ms,
        "pass": incident_enqueued == args.incident_jobs
        and order[: args.incident_jobs] == ["q.vlm.incident"] * args.incident_jobs,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
