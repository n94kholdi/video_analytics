"""Cadence load check: periodic 120s and trigger 30s until a 60s clear.

Usage:
    python scripts/load/trigger_cadence_test.py --periodic 120 --repeat 30 --clear 60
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

from app.postprocess.engine import TriggerEngine  # noqa: E402
from app.postprocess.observation import LightObservation  # noqa: E402
from app.postprocess.settings import (  # noqa: E402
    IncidentSettings,
    PeriodicSettings,
    TriggerSettings,
)
from app.queue import InMemoryBroker  # noqa: E402
from app.queue.testing import FakeClock  # noqa: E402

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--periodic", type=float, default=120.0)
    parser.add_argument("--repeat", type=float, default=30.0)
    parser.add_argument("--clear", type=float, default=60.0)
    parser.add_argument("--horizon", type=float, default=600.0)
    parser.add_argument("--crowded-until", type=float, default=300.0)
    parser.add_argument("--json-out", type=pathlib.Path)
    args = parser.parse_args()

    settings = IncidentSettings(
        periodic=PeriodicSettings(interval_seconds=args.periodic),
        trigger=TriggerSettings(
            repeat_seconds=args.repeat, clear_after_seconds=args.clear
        ),
    )
    clock = FakeClock()
    broker = InMemoryBroker(clock=clock)
    engine = TriggerEngine(
        settings,
        broker,
        clock=clock,
        wall_clock=lambda: datetime.fromtimestamp(clock(), timezone.utc),
    )

    periodic_slots: list[float] = []
    next_periodic = engine.periodic_due("camera-1")
    trigger_fires: list[float] = []
    condition_clear_at = args.crowded_until

    start = clock.value
    for second in range(0, int(args.horizon) + 1):
        elapsed = float(second)
        if next_periodic is not None and clock.value >= next_periodic:
            periodic_slots.append(round(next_periodic - start, 3))
            next_periodic = engine.periodic_due("camera-1")
        people = 12 if elapsed < condition_clear_at else 0
        observation = LightObservation(
            camera_id="camera-1",
            site_id="site-1",
            captured_at_utc=NOW,
            monotonic_ts=elapsed,
            frame_width=1920,
            frame_height=1080,
            people_count=people,
        )
        outcome = engine.ingest(observation)
        if outcome.fired:
            trigger_fires.append(round(clock.value - start, 3))
        while (item := broker.dequeue(["q.vlm.incident"])) is not None:
            broker.ack(item)
        clock.advance(1.0)

    gaps = [b - a for a, b in zip(trigger_fires, trigger_fires[1:])]
    periodic_gaps = [
        b - a for a, b in zip(periodic_slots, periodic_slots[1:])
    ]
    report = {
        "periodic_seconds": args.periodic,
        "repeat_seconds": args.repeat,
        "clear_seconds": args.clear,
        "horizon_seconds": args.horizon,
        "periodic_slots": periodic_slots,
        "periodic_gap_min": min(periodic_gaps) if periodic_gaps else None,
        "periodic_gap_max": max(periodic_gaps) if periodic_gaps else None,
        "trigger_fires": trigger_fires,
        "trigger_gaps": gaps,
        "trigger_stopped_after_clear": engine.gate.is_active("camera-1") is False,
        "pass": (
            bool(periodic_gaps)
            and all(gap >= args.periodic * 0.8 for gap in periodic_gaps)
            and all(abs(gap - args.repeat) < 1e-6 for gap in gaps)
            and len(trigger_fires) == int((args.crowded_until - 1) // args.repeat) + 1
            and engine.gate.is_active("camera-1") is False
        ),
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
