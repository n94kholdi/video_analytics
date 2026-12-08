#!/usr/bin/env python3
"""Prove the rollback path is one action.

Rollback has two layers:

1. Runtime: one ``POST /api/v1/degradation/reset`` (or one ``reset()`` call)
   returns the process to the base workload with no restart.
2. Deployment: one environment change, ``VIDEO_ANALYTICS_PROFILE=<previous>``,
   followed by one compose command. No schema or data migration is involved.

This script proves layer 1 against the real controller and prints the exact
compose command for layer 2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.degradation.ladder import LadderThresholds
from app.degradation.runtime import DegradationController


def main() -> int:
    clock = {"t": 0.0}
    controller = DegradationController(
        thresholds=LadderThresholds(
            queue_sustain_seconds=0.0,
            light_sustain_seconds=0.0,
            escalation_seconds=1.0,
            recovery_seconds=9999.0,
            recovery_step_seconds=1.0,
        ),
        clock=lambda: clock["t"],
    )
    for _ in range(12):
        clock["t"] += 1.0
        controller.observe({"queue_depth_ratio": 1.0, "vram_ratio": 0.97})

    before = controller.status()
    assert before["level"] == 6, before

    decision = controller.reset(reason="canary_abort")
    after = controller.status()

    checks = {
        "started_degraded": before["level"] == 6,
        "one_call": decision.changed is True,
        "level_zero": after["level"] == 0,
        "fps_restored": after["light_fps_scale"] == 1.0,
        "previews_restored": after["previews_enabled"] is True,
        "fruit_restored": after["pipelines"]["vlm_fruit"] is True,
        "periodic_restored": after["pipelines"]["incident_periodic"] is True,
        "shapes_restored": after["incident_shape"]
        == {"frames": 8, "pixels": 384, "max_new_tokens": 220},
        "audit_recorded": after["history"][-1]["reason"] == "canary_abort",
        "second_reset_is_noop": controller.reset().changed is False,
    }

    output = {
        "kind": "rollback-proof",
        "before_level": before["level"],
        "after_level": after["level"],
        "checks": checks,
        "deployment_rollback": {
            "steps": 1,
            "change": "VIDEO_ANALYTICS_PROFILE=<previous profile, e.g. 2x84gb>",
            "command": (
                "docker compose --env-file .env.production "
                "-f docker-compose.production.yml up -d video-analytics inference-vlm"
            ),
            "data_migration": "none",
            "schema_change": "none",
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
