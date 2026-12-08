"""Prove one alert fires and resolves from a simulated SLO breach.

    .venv/bin/python scripts/observability/verify_alerts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.observability.slo import AlertEvaluator  # noqa: E402

EVIDENCE = ROOT.parent / "docs" / "architecture" / "evidence" / "S8"


class Clock:
    def __init__(self) -> None:
        self.value = 1000.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def main() -> int:
    clock = Clock()
    evaluator = AlertEvaluator(clock=clock)
    timeline: list[dict[str, object]] = []

    def step(label: str, values: dict[str, float], advance: float = 0.0) -> None:
        timeline.append({"label": label, "at": clock.value, "alerts": evaluator.evaluate(values)})
        clock.advance(advance)

    breach = {"queue_depth_ratio": 0.95}
    step("breach_start", breach, 1.0)
    step("still_pending", breach, 30.0)
    step("fired_after_30s", breach)
    step("resolved", {"queue_depth_ratio": 0.2}, 1.0)

    fired = timeline[2]["alerts"]
    resolved = timeline[3]["alerts"]
    queue_rule = next(item for item in fired if item["rule"] == "queue_depth_high")
    resolved_rule = next(item for item in resolved if item["rule"] == "queue_depth_high")
    payload = {
        "test": "alert_fire_resolve",
        "rule": "queue_depth_high",
        "threshold": queue_rule["threshold"],
        "breached_value": queue_rule["value"],
        "firing": queue_rule["firing"],
        "pending_seconds_before_fire": queue_rule["pending_seconds"],
        "runbook": queue_rule["runbook"],
        "resolved": resolved_rule["firing"] is False,
        "resolved_at": resolved_rule["resolved_at"],
        "timeline": [
            {
                "label": item["label"],
                "at": item["at"],
                "queue_rule": next(
                    (entry for entry in item["alerts"] if entry["rule"] == "queue_depth_high"),
                    None,
                ),
            }
            for item in timeline
        ],
        "gate": {
            "alert_fires_from_simulated_breach": queue_rule["firing"] is True,
            "alert_names_runbook": queue_rule["runbook"].endswith("#queue-depth-high"),
            "alert_resolves": resolved_rule["firing"] is False,
        },
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "alert-firing.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["gate"], indent=2))
    print(f"evidence: {path}")
    return 0 if all(payload["gate"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
