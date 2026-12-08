"""SLO rules and alert state, evaluated from the same scrape the dashboard uses.

A rule fires only after the breach holds for ``for_seconds``. That removes the
single-sample flap that makes an alert useless. Firing and resolving both expose
a metric and appear in the status JSON, and every rule names its runbook anchor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import Callable, Mapping

RUNBOOK = "docs/architecture/runbooks/RUNBOOK-S8.md"

_SEVERITIES = frozenset({"info", "warning", "critical"})


@dataclass(frozen=True, slots=True)
class SloRule:
    """One alerting rule over one bounded input."""

    name: str
    input_key: str
    comparator: str
    threshold: float
    severity: str
    for_seconds: float
    summary: str
    runbook_anchor: str

    def __post_init__(self) -> None:
        if self.comparator not in {"gt", "lt"}:
            raise ValueError(f"rule {self.name}: comparator must be gt or lt")
        if self.severity not in _SEVERITIES:
            raise ValueError(f"rule {self.name}: unknown severity {self.severity!r}")
        if self.for_seconds < 0:
            raise ValueError(f"rule {self.name}: for_seconds must be >= 0")

    def breached(self, value: float) -> bool:
        return value > self.threshold if self.comparator == "gt" else value < self.threshold


@dataclass
class AlertState:
    rule: SloRule
    value: float | None = None
    breached_since: float | None = None
    firing: bool = False
    fired_at: float | None = None
    resolved_at: float | None = None
    evaluations: int = 0

    def to_dict(self, now: float | None = None) -> dict[str, object]:
        current = monotonic() if now is None else now
        return {
            "rule": self.rule.name,
            "severity": self.rule.severity,
            "summary": self.rule.summary,
            "input": self.rule.input_key,
            "comparator": self.rule.comparator,
            "threshold": self.rule.threshold,
            "value": self.value,
            "breached": (
                None if self.value is None else self.rule.breached(self.value)
            ),
            "firing": self.firing,
            "pending_seconds": (
                0.0
                if self.breached_since is None
                else round(max(0.0, current - self.breached_since), 3)
            ),
            "fired_at": self.fired_at,
            "resolved_at": self.resolved_at,
            "runbook": f"{RUNBOOK}#{self.rule.runbook_anchor}",
        }


def default_rules(environ: Mapping[str, str] | None = None) -> tuple[SloRule, ...]:
    """SLO defaults from PLANNING section 8 and section 9."""

    import os

    env = os.environ if environ is None else environ

    def number(key: str, default: float) -> float:
        try:
            return float(env.get(key, default))
        except (TypeError, ValueError):
            return default

    return (
        SloRule(
            "light_p95_latency",
            "light_p95_ms",
            "gt",
            number("SLO_LIGHT_P95_MS", 1500),
            "warning",
            60,
            "Light detection p95 above the 1.5 s SLO.",
            "light-p95-latency",
        ),
        SloRule(
            "incident_p95_latency",
            "incident_p95_ms",
            "gt",
            number("SLO_INCIDENT_P95_MS", 5000),
            "critical",
            60,
            "Incident VLM p95 above the 5 s SLO.",
            "incident-p95-latency",
        ),
        SloRule(
            "queue_depth_high",
            "queue_depth_ratio",
            "gt",
            number("SLO_QUEUE_DEPTH_RATIO", 0.8),
            "warning",
            30,
            "A bounded queue is above 80% depth.",
            "queue-depth-high",
        ),
        SloRule(
            "queue_oldest_age",
            "queue_oldest_age_ms",
            "gt",
            number("SLO_QUEUE_OLDEST_AGE_MS", 60_000),
            "warning",
            30,
            "Oldest queued message is older than one minute.",
            "queue-oldest-age",
        ),
        SloRule(
            "vram_high",
            "vram_ratio",
            "gt",
            number("SLO_VRAM_RATIO", 0.9),
            "warning",
            30,
            "GPU VRAM above 90%.",
            "vram-high",
        ),
        SloRule(
            "gpu_temperature",
            "gpu_temperature_c",
            "gt",
            number("SLO_GPU_TEMPERATURE_C", 85),
            "critical",
            30,
            "GPU temperature near the vendor limit.",
            "gpu-temperature",
        ),
        SloRule(
            "frame_age_p95",
            "frame_age_p95_ms",
            "gt",
            number("SLO_FRAME_AGE_P95_MS", 1500),
            "warning",
            60,
            "Delivered frame age p95 above the light TTL.",
            "frame-age-p95",
        ),
        SloRule(
            "drop_ratio",
            "drop_ratio",
            "gt",
            number("SLO_DROP_RATIO", 0.01),
            "critical",
            60,
            "More than 1% of admitted work was dropped.",
            "drop-ratio",
        ),
        SloRule(
            "decode_error_ratio",
            "decode_error_ratio",
            "gt",
            number("SLO_DECODE_ERROR_RATIO", 0.05),
            "warning",
            60,
            "Decode error rate above 5%.",
            "decode-error-ratio",
        ),
        SloRule(
            "outbox_age",
            "outbox_age_seconds",
            "gt",
            number("SLO_OUTBOX_AGE_SECONDS", 300),
            "critical",
            60,
            "Analytics outbox age above five minutes.",
            "outbox-age",
        ),
        SloRule(
            "dlq_pending",
            "dlq_pending",
            "gt",
            number("SLO_DLQ_PENDING", 50),
            "warning",
            300,
            "Dead-letter queue has an unreplayed backlog.",
            "dlq-pending",
        ),
    )


class AlertEvaluator:
    """Stateful alert engine with ``for`` hysteresis and explicit resolution."""

    def __init__(
        self,
        rules: tuple[SloRule, ...] | None = None,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._clock = clock
        self._rules = rules or default_rules()
        self._states: dict[str, AlertState] = {
            rule.name: AlertState(rule=rule) for rule in self._rules
        }

    @property
    def rules(self) -> tuple[SloRule, ...]:
        return self._rules

    def evaluate(self, values: Mapping[str, float | None]) -> list[dict[str, object]]:
        now = self._clock()
        for rule in self._rules:
            state = self._states[rule.name]
            raw = values.get(rule.input_key)
            state.value = None if raw is None else float(raw)
            state.evaluations += 1
            if state.value is None:
                continue
            if rule.breached(state.value):
                if state.breached_since is None:
                    state.breached_since = now
                if not state.firing and now - state.breached_since >= rule.for_seconds:
                    state.firing = True
                    state.fired_at = now
                    state.resolved_at = None
            else:
                if state.firing:
                    state.firing = False
                    state.resolved_at = now
                state.breached_since = None
        return self.states()

    def states(self) -> list[dict[str, object]]:
        now = self._clock()
        return [self._states[rule.name].to_dict(now) for rule in self._rules]

    def firing(self) -> list[dict[str, object]]:
        return [state for state in self.states() if state["firing"]]

    def summary(self) -> dict[str, object]:
        states = self.states()
        return {
            "runbook": RUNBOOK,
            "firing": [state["rule"] for state in states if state["firing"]],
            "critical": [
                state["rule"]
                for state in states
                if state["firing"] and state["severity"] == "critical"
            ],
            "alerts": states,
        }

    def render_prometheus(self) -> str:
        lines = [
            "# HELP video_slo_alert Alert rule state; 1 means firing.",
            "# TYPE video_slo_alert gauge",
        ]
        for state in self.states():
            rule = state["rule"]
            severity = state["severity"]
            lines.append(
                f'video_slo_alert{{rule="{rule}",severity="{severity}"}} '
                f'{1 if state["firing"] else 0}'
            )
        lines.append("# HELP video_slo_value Current value of the rule input.")
        lines.append("# TYPE video_slo_value gauge")
        for state in self.states():
            if state["value"] is None:
                continue
            lines.append(
                f'video_slo_value{{rule="{state["rule"]}"}} {state["value"]}'
            )
        lines.append("# HELP video_slo_threshold Configured alert threshold.")
        lines.append("# TYPE video_slo_threshold gauge")
        for state in self.states():
            lines.append(
                f'video_slo_threshold{{rule="{state["rule"]}"}} {state["threshold"]}'
            )
        lines.append("# HELP video_slo_pending_seconds Time the breach has held.")
        lines.append("# TYPE video_slo_pending_seconds gauge")
        for state in self.states():
            lines.append(
                f'video_slo_pending_seconds{{rule="{state["rule"]}"}} '
                f'{state["pending_seconds"]}'
            )
        return "\n".join(lines) + "\n"
