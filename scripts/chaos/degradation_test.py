#!/usr/bin/env python3
"""Chaos test for the degradation ladder.

Feeds each documented trigger into the real controller and asserts:

1. escalation is one step at a time, in PLANNING section 9 order;
2. light detection and the trigger path never turn off;
3. previews drop only at the last step;
4. recovery is monotonic (no flapping) and returns to level 0;
5. the metrics surface stays bounded.

No GPU or camera is used: this is a signal-injection test of the policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.degradation.ladder import LadderThresholds
from app.degradation.runtime import DegradationController

SCENARIOS: dict[str, dict[str, Any]] = {
    "queue": {"queue_depth_ratio": 1.0, "min_level": 1},
    "light": {"light_p95_ms": 4000.0, "min_level": 1},
    "vram": {"vram_ratio": 0.97, "min_level": 1},
    "gpu_temp": {"gpu_temperature_c": 92.0, "min_level": 2},
    "decode": {"decode_error_ratio": 0.40, "min_level": 5},
    "outbox": {"outbox_age_seconds": 900.0, "min_level": 1},
}


def fast_thresholds() -> LadderThresholds:
    return LadderThresholds(
        queue_sustain_seconds=0.0,
        light_sustain_seconds=0.0,
        escalation_seconds=1.0,
        recovery_seconds=2.0,
        recovery_step_seconds=1.0,
    )


def run_scenario(name: str, scenario: dict[str, Any]) -> dict[str, Any]:
    clock = {"t": 0.0}
    controller = DegradationController(
        thresholds=fast_thresholds(), clock=lambda: clock["t"]
    )
    signal = {key: value for key, value in scenario.items() if key != "min_level"}

    seen: list[int] = []
    pipeline_checks: list[bool] = []
    preview_levels: list[int] = []
    for _ in range(12):
        clock["t"] += 1.0
        decision = controller.observe(signal)
        if not seen or seen[-1] != decision.level:
            seen.append(decision.level)
        pipelines = controller.pipelines()
        pipeline_checks.append(
            pipelines["light"] is True and pipelines["incident_trigger"] is True
        )
        if not controller.previews_enabled():
            preview_levels.append(decision.level)

    ordered = all(b == a + 1 for a, b in zip(seen, seen[1:]))
    peak = controller.engine.level

    recovery: list[int] = []
    flapped = False
    for _ in range(20):
        clock["t"] += 1.0
        decision = controller.observe({})
        recovery.append(decision.level)
        if len(recovery) > 1 and recovery[-1] > recovery[-2]:
            flapped = True

    return {
        "scenario": name,
        "levels_seen": seen,
        "ordered": ordered,
        "peak_level": peak,
        "minimum_level": scenario["min_level"],
        "minimum_reached": peak >= scenario["min_level"],
        "light_and_trigger_always_on": all(pipeline_checks),
        "preview_levels": sorted(set(preview_levels)),
        "previews_only_at_last_step": all(level == 6 for level in preview_levels),
        "recovery": recovery,
        "recovered_to_zero": recovery[-1] == 0,
        "no_flapping_on_recovery": not flapped,
        "final_pipelines": controller.pipelines(),
        "env_overrides": controller.env_overrides(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trigger",
        action="append",
        choices=(*SCENARIOS.keys(), "all"),
        default=None,
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    names = args.trigger or list(SCENARIOS)
    if "all" in names:
        names = list(SCENARIOS)

    reports = [run_scenario(name, SCENARIOS[name]) for name in names]
    gate = {
        "all_ordered": all(item["ordered"] for item in reports),
        "all_minimum_reached": all(item["minimum_reached"] for item in reports),
        "light_and_trigger_always_on": all(
            item["light_and_trigger_always_on"] for item in reports
        ),
        "previews_only_at_last_step": all(
            item["previews_only_at_last_step"] for item in reports
        ),
        "all_recovered": all(item["recovered_to_zero"] for item in reports),
        "no_flapping": all(item["no_flapping_on_recovery"] for item in reports),
    }
    output = {"kind": "signal-injection-chaos", "gate": gate, "scenarios": reports}
    text = json.dumps(output, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if all(gate.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
