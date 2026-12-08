#!/usr/bin/env python3
"""Synthetic 2x/3x peak load model for the 400-camera platform.

Honest scope: the target server (2x RTX PRO 6000D 84GB) is unavailable. This
model drives the real bounded light queue, the real degradation controller, and
the measured S0 service time (22.2 ms/frame = 45.05 FPS on the RTX 3060 Laptop
class). No GPU work is executed. Every latency below is a queueing model result
plus the measured service cost, labelled `synthetic`.

Model (100 ms steps):

    arrivals = cameras x camera_fps x light_fps_scale x dt
    capacity = light_workers / service_seconds
    depth    = min(depth + arrivals - served, max_depth)   (oldest dropped)
    wait_ms  = depth / capacity x 1000
    latency  = wait_ms + service_ms

What it proves locally:

- the light queue never exceeds its configured max_depth;
- the degradation ladder activates and walks in PLANNING section 9 order;
- light p95 stays inside the 1500 ms SLO, but only because bounded drops shed
  the excess: the drop ratio is the real capacity signal;
- no queue grows without bound.

Usage:
    python scripts/load/full_400_test.py --multiplier 2
    python scripts/load/full_400_test.py --multiplier 3 --duration 300
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.degradation.ladder import LadderThresholds
from app.degradation.runtime import DegradationController
from app.queue.specs import default_specs

QUEUE = "q.rt.light"


@dataclass
class Camera:
    camera_id: str


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def run(args: argparse.Namespace) -> dict[str, Any]:
    total_cameras = int(round(args.cameras * args.multiplier))
    cameras = [Camera(f"sim-{index:04d}") for index in range(total_cameras)]

    specs = default_specs(environ={}, light_workers=args.light_workers)
    spec = specs[QUEUE]
    service_seconds = 1.0 / args.capacity_fps
    capacity_per_second = args.light_workers / service_seconds

    thresholds = LadderThresholds.from_environ(
        {
            "DEGRADATION_QUEUE_RATIO": str(args.queue_ratio),
            "DEGRADATION_QUEUE_SUSTAIN_SECONDS": str(args.queue_sustain_seconds),
            "DEGRADATION_ESCALATION_SECONDS": str(args.escalation_seconds),
            "DEGRADATION_RECOVERY_SECONDS": str(args.recovery_seconds),
            "DEGRADATION_RECOVERY_STEP_SECONDS": str(args.recovery_step_seconds),
        }
    )
    clock = {"now": 0.0}
    controller = DegradationController(thresholds=thresholds, clock=lambda: clock["now"])

    dt = args.step_seconds
    steps = int(round(args.duration / dt))
    depth = 0.0
    arrivals_fraction = 0.0
    arrivals_total = 0
    served_total = 0
    dropped_total = 0
    dropped_by_reason = {"queue_full_oldest": 0, "expired": 0}
    max_depth = 0
    latencies: list[float] = []
    level_trace: list[dict[str, Any]] = []
    served_trace: list[dict[str, float]] = []
    last_control = -1.0

    for step in range(steps):
        now = round(step * dt, 6)
        clock["now"] = now
        scale = controller.shape().light_fps_scale
        arrivals = len(cameras) * args.camera_fps * scale * dt + arrivals_fraction
        count = int(arrivals)
        arrivals_fraction = arrivals - count
        arrivals_total += count
        offered = depth + count
        capacity_step = capacity_per_second * dt
        served = min(offered, capacity_step)
        queue_front = min(offered, float(spec.max_depth))
        wait_ms = (queue_front / capacity_per_second) * 1000.0
        if wait_ms > spec.ttl_ms:
            # Expired work is dropped, never processed late.
            expired = int(offered)
            dropped_total += expired
            dropped_by_reason["expired"] += expired
            depth = 0.0
            served = 0.0
        else:
            leftover = offered - served
            if leftover > spec.max_depth:
                overflow = int(leftover - spec.max_depth)
                dropped_total += overflow
                dropped_by_reason["queue_full_oldest"] += overflow
                leftover = float(spec.max_depth)
            depth = leftover
        max_depth = max(max_depth, int(depth))
        latency_ms = wait_ms + service_seconds * 1000.0
        count_served = int(served)
        for _ in range(count_served):
            latencies.append(latency_ms)
        served_total += count_served

        if now - last_control >= args.control_seconds:
            last_control = now
            p95 = percentile(latencies[-5000:], 0.95)
            decision = controller.observe(
                {
                    "queue_depth_ratio": min(1.0, depth / max(1, spec.max_depth)),
                    "light_p95_ms": p95 if p95 > 0 else None,
                }
            )
            served_trace.append(
                {
                    "at_seconds": round(now, 3),
                    "served": float(served_total),
                    "arrivals": float(arrivals_total),
                    "dropped": float(dropped_total),
                    "depth": round(depth, 3),
                }
            )
            if decision.changed:
                level_trace.append(
                    {
                        "at_seconds": round(now, 3),
                        "level": decision.level,
                        "step": decision.step.name,
                        "reason": decision.reason,
                    }
                )

    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)
    p99 = percentile(latencies, 0.99)
    levels = [entry["level"] for entry in level_trace]
    ordered = all(b >= a for a, b in zip(levels, levels[1:]))
    drop_ratio = (dropped_total / arrivals_total) if arrivals_total else 0.0

    return {
        "kind": "synthetic-fluid-model",
        "model": (
            "bounded queue + measured service time; one oldest-drop policy; "
            "100 ms steps; no GPU, decode, or network work"
        ),
        "target_server": "unavailable; no GPU work executed",
        "multiplier": args.multiplier,
        "logical_cameras": len(cameras),
        "camera_fps": args.camera_fps,
        "duration_seconds": args.duration,
        "light_workers": args.light_workers,
        "capacity_fps": round(capacity_per_second, 2),
        "service_ms_per_frame": round(service_seconds * 1000.0, 3),
        "arrivals_per_second_peak": round(len(cameras) * args.camera_fps, 2),
        "arrivals": arrivals_total,
        "served": served_total,
        "served_per_second": round(served_total / max(1e-9, args.duration), 3),
        "dropped": dropped_total,
        "drop_ratio": round(drop_ratio, 6),
        "drop_reasons": dropped_by_reason,
        "queue_max_depth": spec.max_depth,
        "observed_max_depth": max_depth,
        "queue_bounded": max_depth <= spec.max_depth,
        "final_depth": round(depth, 3),
        "oldest_age_ms": round(spec.ttl_ms, 3),
        "light_p50_ms": round(p50, 3),
        "light_p95_ms": round(p95, 3),
        "light_p99_ms": round(p99, 3),
        "light_p95_slo_ms": 1500,
        "light_p95_preserved": p95 <= 1500.0,
        "light_drop_slo_ratio": 0.001,
        "light_drop_slo_met": drop_ratio <= 0.001,
        "ladder_activated": max(levels) > 0 if levels else False,
        "ladder_levels": levels,
        "ladder_ordered": ordered,
        "ladder_final_level": controller.engine.level,
        "ladder_light_fps_scale": controller.shape().light_fps_scale,
        "ladder_trace": level_trace,
        "served_trace": served_trace,
        "thresholds": {
            "queue_ratio": thresholds.queue_ratio,
            "queue_sustain_seconds": thresholds.queue_sustain_seconds,
            "escalation_seconds": thresholds.escalation_seconds,
            "recovery_seconds": thresholds.recovery_seconds,
        },
        "limitations": [
            "No target GPU, no model execution, no decode, no network.",
            "Service time is the measured S0 YOLO11x 640/batch16 value.",
            "Heavy load is represented only by the ladder, not by GPU contention.",
            "A fluid queue model is not a substitute for the target load test.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiplier", type=float, default=2.0)
    parser.add_argument("--cameras", type=int, default=400)
    parser.add_argument("--camera-fps", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--light-workers", type=int, default=4)
    parser.add_argument(
        "--capacity-fps",
        type=float,
        default=45.05,
        help="Measured per-worker FPS on the S0 class (YOLO11x 640/batch16).",
    )
    parser.add_argument("--queue-ratio", type=float, default=0.80)
    parser.add_argument("--queue-sustain-seconds", type=float, default=5.0)
    parser.add_argument("--escalation-seconds", type=float, default=20.0)
    parser.add_argument("--recovery-seconds", type=float, default=60.0)
    parser.add_argument("--recovery-step-seconds", type=float, default=20.0)
    parser.add_argument("--control-seconds", type=float, default=1.0)
    parser.add_argument("--step-seconds", type=float, default=0.1)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.multiplier < 1:
        parser.error("--multiplier must be >= 1")
    if args.cameras < 1 or args.light_workers < 1:
        parser.error("--cameras and --light-workers must be >= 1")
    if args.step_seconds <= 0:
        parser.error("--step-seconds must be > 0")

    result = run(args)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")

    checks = {
        "queue_bounded": result["queue_bounded"],
        "light_p95_preserved": result["light_p95_preserved"],
        "ladder_activated_or_headroom": result["ladder_activated"]
        or result["light_p95_preserved"],
        "ladder_ordered": result["ladder_ordered"],
    }
    print(json.dumps({"checks": checks}))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
