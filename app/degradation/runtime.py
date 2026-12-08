"""Process-wide degradation state.

The controller is the only actuator. It reads a signal snapshot, runs the pure
ladder from :mod:`app.degradation.ladder`, and exposes the effective workload.

Enforcement points wired in this session:

- fleet light sampling asks :func:`controller` for the effective interval;
- the live monitor asks whether previews are enabled.

Heavy pipelines (fruit VLM, SAM cadence, periodic incident) live in other
services. ``env_overrides()`` is the contract they read; no model client holds
trigger logic.
"""

from __future__ import annotations

import os
from threading import Lock
from time import monotonic
from typing import Mapping, Sequence

from app.degradation.ladder import (
    LEVEL_MAX,
    LadderDecision,
    LadderEngine,
    LadderThresholds,
    STEPS,
    TRIGGER_NAMES,
)


def _flag(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def queue_ratio(
    snapshots: Sequence[object],
    *,
    queues: Sequence[str] = ("q.rt.light", "q.vlm.incident"),
) -> float | None:
    """Highest depth ratio on the protected queues.

    Fruit queues are deliberately excluded: they are lowest priority and are
    supposed to be full under overload.
    """

    ratios: list[float] = []
    for snapshot in snapshots:
        name = getattr(snapshot, "queue", None)
        if name not in queues:
            continue
        depth = float(getattr(snapshot, "depth", 0) or 0)
        max_depth = float(getattr(snapshot, "max_depth", 0) or 0)
        if max_depth > 0:
            ratios.append(depth / max_depth)
    return max(ratios) if ratios else None


class DegradationController:
    """Thread-safe actuator for one process."""

    def __init__(
        self,
        *,
        thresholds: LadderThresholds | None = None,
        clock=monotonic,
        enabled: bool = True,
    ) -> None:
        self.thresholds = thresholds or LadderThresholds()
        self.engine = LadderEngine(self.thresholds)
        self.enabled = enabled
        self._clock = clock
        self._lock = Lock()
        self._last: LadderDecision | None = None
        self._transitions: dict[tuple[int, int], int] = {}
        self._reset_count = 0

    # -- actuation --------------------------------------------------------
    def observe(
        self,
        signals: Mapping[str, float | None],
        *,
        queue_snapshots: Sequence[object] = (),
    ) -> LadderDecision:
        now = self._clock()
        merged = dict(signals)
        protected_ratio = queue_ratio(queue_snapshots) if queue_snapshots else None
        if protected_ratio is not None:
            merged[TRIGGER_NAMES[0]] = protected_ratio
        elif TRIGGER_NAMES[0] not in merged:
            merged[TRIGGER_NAMES[0]] = None
        with self._lock:
            if not self.enabled:
                decision = LadderDecision(
                    level=0,
                    step=STEPS[0],
                    reason="disabled",
                    triggers=(),
                    changed=False,
                    since=now,
                )
                self._last = decision
                return decision
            previous = self.engine.level
            decision = self.engine.observe(merged, now=now)
            if decision.level != previous:
                key = (previous, decision.level)
                self._transitions[key] = self._transitions.get(key, 0) + 1
            self._last = decision
            return decision

    def evaluate(
        self,
        signals: Mapping[str, float | None],
    ) -> LadderDecision:
        """Single-shot evaluation without new queue snapshots."""

        return self.observe(signals, queue_snapshots=())

    def reset(self, reason: str = "operator_rollback") -> LadderDecision:
        """One action returns the process to the base workload."""

        now = self._clock()
        with self._lock:
            previous = self.engine.level
            decision = self.engine.reset(now=now, reason=reason)
            if previous != 0:
                key = (previous, 0)
                self._transitions[key] = self._transitions.get(key, 0) + 1
                self._reset_count += 1
            self._last = decision
            return decision

    # -- effective workload ----------------------------------------------
    def shape(self):
        return STEPS[self.engine.level].shape

    def light_fps(self, base_fps: float) -> float:
        return round(max(0.01, base_fps * self.shape().light_fps_scale), 4)

    def effective_interval_seconds(self, base_seconds: float) -> float:
        shape = self.shape()
        if shape.light_fps_scale <= 0:
            return base_seconds
        return base_seconds / shape.light_fps_scale

    def previews_enabled(self) -> bool:
        return self.shape().previews

    def pipelines(self) -> dict[str, bool]:
        shape = self.shape()
        return {
            "light": True,
            "incident_trigger": shape.incident_trigger,
            "incident_periodic": shape.incident_periodic,
            "sam_fruit": shape.sam_fruit,
            "vlm_fruit": shape.vlm_fruit,
        }

    def env_overrides(self) -> dict[str, str]:
        """Contract for services that enforce their own pipelines.

        These keys are read at pipeline admission, never inside a model client.
        """

        shape = self.shape()
        last = self._last
        return {
            "DEGRADATION_LEVEL": str(self.engine.level),
            "DEGRADATION_REASON": last.reason if last is not None else "none",
            "DEGRADATION_LIGHT_FPS_SCALE": str(shape.light_fps_scale),
            "DEGRADATION_SAM_INTERVAL_MULTIPLIER": str(shape.sam_interval_multiplier),
            "DEGRADATION_SAM_REUSE_MASK": "true" if shape.sam_reuse_mask else "false",
            "DEGRADATION_INCIDENT_FRAMES": str(shape.incident_frames),
            "DEGRADATION_INCIDENT_PIXELS": str(shape.incident_pixels),
            "DEGRADATION_INCIDENT_MAX_NEW_TOKENS": str(shape.incident_tokens),
            "DEGRADATION_PREVIEWS_ENABLED": "true" if shape.previews else "false",
        }

    # -- read surfaces ----------------------------------------------------
    def status(self) -> dict[str, object]:
        step = STEPS[self.engine.level]
        last = self._last
        return {
            "enabled": self.enabled,
            "level": self.engine.level,
            "max_level": LEVEL_MAX,
            "name": step.name,
            "reason": last.reason if last is not None else "none",
            "since": self.engine.since,
            "light_fps_scale": step.shape.light_fps_scale,
            "pipelines": self.pipelines(),
            "incident_shape": {
                "frames": step.shape.incident_frames,
                "pixels": step.shape.incident_pixels,
                "max_new_tokens": step.shape.incident_tokens,
            },
            "previews_enabled": step.shape.previews,
            "sam": {
                "interval_multiplier": step.shape.sam_interval_multiplier,
                "reuse_mask": step.shape.sam_reuse_mask,
            },
            "triggers": [
                item.to_dict() for item in (last.triggers if last is not None else ())
            ],
            "history": list(self.engine.history[-10:]),
            "resets": self._reset_count,
            "overrides": self.env_overrides(),
        }

    def render_prometheus(self) -> str:
        step = STEPS[self.engine.level]
        last = self._last
        lines = [
            "# HELP video_degradation_enabled Whether the ladder actuator is on.",
            "# TYPE video_degradation_enabled gauge",
            f"video_degradation_enabled {1 if self.enabled else 0}",
            "# HELP video_degradation_level Current ladder level, 0 is normal.",
            "# TYPE video_degradation_level gauge",
            f"video_degradation_level {self.engine.level}",
            "# HELP video_degradation_active 1 when the ladder is above level 0.",
            "# TYPE video_degradation_active gauge",
            f"video_degradation_active {1 if self.engine.level > 0 else 0}",
            "# HELP video_degradation_light_fps_scale Effective light FPS multiplier.",
            "# TYPE video_degradation_light_fps_scale gauge",
            f"video_degradation_light_fps_scale {step.shape.light_fps_scale}",
            "# HELP video_degradation_previews_enabled 1 when previews are still produced.",
            "# TYPE video_degradation_previews_enabled gauge",
            f"video_degradation_previews_enabled {1 if step.shape.previews else 0}",
            "# HELP video_degradation_transitions_total Ladder level transitions.",
            "# TYPE video_degradation_transitions_total counter",
        ]
        for (source, target), count in sorted(self._transitions.items()):
            lines.append(
                f'video_degradation_transitions_total{{from="{source}",to="{target}"}} {count}'
            )
        lines.append(
            "# HELP video_degradation_trigger 1 when a trigger rule is breaching."
        )
        lines.append("# TYPE video_degradation_trigger gauge")
        active = {item.rule for item in (last.triggers if last is not None else ())}
        for rule in TRIGGER_NAMES:
            lines.append(
                f'video_degradation_trigger{{rule="{rule}"}} {1 if rule in active else 0}'
            )
        lines.append(
            "# HELP video_degradation_pipeline_enabled Effective pipeline admission."
        )
        lines.append("# TYPE video_degradation_pipeline_enabled gauge")
        for name, enabled in self.pipelines().items():
            lines.append(
                f'video_degradation_pipeline_enabled{{pipeline="{name}"}} '
                f"{1 if enabled else 0}"
            )
        return "\n".join(lines) + "\n"


_CONTROLLER: DegradationController | None = None
_LOCK = Lock()


def controller() -> DegradationController:
    global _CONTROLLER
    with _LOCK:
        if _CONTROLLER is None:
            _CONTROLLER = DegradationController(
                thresholds=LadderThresholds.from_environ(os.environ),
                enabled=_flag(os.environ.get("VIDEO_ANALYTICS_DEGRADATION_ENABLED"), True),
            )
        return _CONTROLLER


def set_controller(value: DegradationController | None) -> None:
    global _CONTROLLER
    with _LOCK:
        _CONTROLLER = value


def reset_controller() -> None:
    set_controller(None)
