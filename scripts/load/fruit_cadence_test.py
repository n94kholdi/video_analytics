#!/usr/bin/env python3
"""Fruit cadence load test (S5 gate).

Runs the real dispatcher, the real bounded queues, and the real in-memory twins
against a synthetic fleet. No GPU and no database are touched.

    python scripts/load/fruit_cadence_test.py --cameras 80 --interval 300 --duration 1800

Exit code is 0 only when the fleet sustains the interval with no backlog, no
drops, no duplicate claims, and no failed run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.fruit.settings import FruitSettings  # noqa: E402
from app.fruit.testing import build_harness, run_simulation  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, default=80)
    parser.add_argument("--interval", type=int, default=300, help="count interval seconds")
    parser.add_argument("--duration", type=int, default=1800, help="simulated seconds")
    parser.add_argument("--sweep", type=int, default=15, help="sweep every N seconds")
    parser.add_argument("--stages-per-second", type=int, default=4)
    parser.add_argument("--no-quality", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    settings = FruitSettings(
        enabled=True,
        backend="memory",
        sweep_interval_seconds=float(args.sweep),
        max_claims_per_tick=16,
        max_in_flight=4,
        manual_reserved_slots=1,
    )
    from app.fruit.testing import FakeClock  # noqa: E402

    harness = build_harness(FakeClock(), settings)
    result = run_simulation(
        harness,
        cameras=args.cameras,
        interval_minutes=max(1, args.interval // 60),
        duration_seconds=args.duration,
        sweep_every_seconds=args.sweep,
        stages_per_second=args.stages_per_second,
        quality=not args.no_quality,
    )

    payload = {
        "cameras": result.cameras,
        "intervalSeconds": args.interval,
        "durationSeconds": result.duration_seconds,
        "due": result.due,
        "completed": result.completed,
        "failed": result.failed,
        "dropped": result.dropped,
        "duplicate": result.duplicate,
        "maxQueueDepth": result.max_depth,
        "finalQueueDepth": result.final_depth,
        "meanRunsPerCamera": round(result.mean_runs_per_camera, 3),
        "minGapSeconds": round(result.min_gap_seconds, 2),
        "p95LatenessSeconds": round(result.p95_lateness_seconds, 2),
        "metrics": dict(harness.metrics.snapshot()),
        "verdict": "PASS" if _passes(result) else "FAIL",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"\n{result.cameras} cameras every {args.interval}s for {result.duration_seconds}s: "
        f"due={result.due} completed={result.completed} failed={result.failed} "
        f"dropped={result.dropped} maxDepth={result.max_depth} finalDepth={result.final_depth} "
        f"p95Late={result.p95_lateness_seconds:.2f}s"
    )
    return 0 if payload["verdict"] == "PASS" else 1


def _passes(result) -> bool:  # noqa: ANN001 - LoadResult
    return (
        result.failed == 0
        and result.dropped == 0
        and result.duplicate == 0
        and result.final_depth == 0
        and result.max_depth <= 32
        and result.completed == result.due
    )


if __name__ == "__main__":
    raise SystemExit(main())
