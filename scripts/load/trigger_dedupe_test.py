"""Dedupe/cooldown load check: 1000 duplicate triggers consume one job.

Usage:
    python scripts/load/trigger_dedupe_test.py --events 1000 --cooldown 300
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
from app.postprocess.rules import INTRUSION  # noqa: E402
from app.postprocess.settings import IncidentSettings, TriggerSettings  # noqa: E402
from app.queue import InMemoryBroker  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--cooldown", type=float, default=300.0)
    parser.add_argument("--json-out", type=pathlib.Path)
    parser.add_argument("--log-out", type=pathlib.Path)
    args = parser.parse_args()

    settings = IncidentSettings(
        trigger=TriggerSettings(
            rule_cooldown_seconds={INTRUSION.rule_id: args.cooldown}
        )
    )
    broker = InMemoryBroker()
    engine = TriggerEngine(settings, broker)
    fired = 0
    suppressed_cooldown = 0
    log = [] if args.log_out else None

    for index in range(args.events):
        event = Event(
            event_id=f"event-{index}",
            event_type="restricted_area_confirmed",
            camera_id="camera-1",
            timestamp=datetime.now(timezone.utc).timestamp(),
            track_id=index % 7,
            zone_id="zone-a",
        )
        outcome = engine.ingest_event(event)
        accepted = bool(outcome and outcome.fired)
        fired += int(accepted)
        if outcome:
            suppressed_cooldown += outcome.suppressed["cooldown"]
        if log is not None and (accepted or index < 5):
            log.append(
                {
                    "index": index,
                    "trace_id": event.event_id,
                    "fired": accepted,
                    "suppressed": dict(outcome.suppressed) if outcome else {},
                }
            )

    passed = fired == 1 and broker.depth("q.vlm.incident") == 1
    report = {
        "events": args.events,
        "cooldown_seconds": args.cooldown,
        "fired": fired,
        "suppressed_cooldown": suppressed_cooldown,
        "queue_depth": broker.depth("q.vlm.incident"),
        "dlq_depth": len(broker.dlq_entries("q.postprocess")),
        "pass": passed,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.log_out and log is not None:
        args.log_out.parent.mkdir(parents=True, exist_ok=True)
        args.log_out.write_text(
            "\n".join(json.dumps(item) for item in log) + "\n", encoding="utf-8"
        )
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
