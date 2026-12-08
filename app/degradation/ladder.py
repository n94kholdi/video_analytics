"""The degradation ladder.

PLANNING section 9 fixes the order:

1. Stop fruit quality VLM.
2. Reduce SAM fruit frequency (or reuse the previous mask).
3. Stop periodic incident VLM; keep trigger-based incident.
4. Reduce incident frame count and input resolution.
5. Reduce light FPS for low-priority camera groups.
6. Drop previews and non-critical overlays.

Invariants enforced at construction:

- light stays on at every level;
- trigger-based incident stays on at every level;
- the level never exceeds ``LEVEL_MAX``;
- escalation is one step at a time, so the order is observable;
- recovery needs a sustained clear window, so the ladder does not flap.

This module is pure: it takes a signal snapshot and a clock value. It never
imports a model client, a broker, or a web framework.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from typing import Mapping

LEVEL_MAX = 6

# Canonical trigger names. Labels stay bounded: six rules, never a camera id.
TRIGGER_QUEUE = "queue_depth_ratio"
TRIGGER_LIGHT = "light_p95_ms"
TRIGGER_VRAM = "vram_ratio"
TRIGGER_GPU_TEMP = "gpu_temperature_c"
TRIGGER_DECODE = "decode_error_ratio"
TRIGGER_OUTBOX = "outbox_age_seconds"

TRIGGER_NAMES: tuple[str, ...] = (
    TRIGGER_QUEUE,
    TRIGGER_LIGHT,
    TRIGGER_VRAM,
    TRIGGER_GPU_TEMP,
    TRIGGER_DECODE,
    TRIGGER_OUTBOX,
)


class LadderConfigError(ValueError):
    """Raised when a threshold or a step would break a documented invariant."""


def _env_float(
    environ: Mapping[str, str], key: str, default: float, *, low: float, high: float
) -> float:
    raw = environ.get(key)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise LadderConfigError(f"{key} must be numeric, got {raw!r}") from exc
    if not low <= value <= high:
        raise LadderConfigError(f"{key} must be in [{low}, {high}], got {value}")
    return value


@dataclass(frozen=True, slots=True)
class LadderThresholds:
    """Config-driven trigger thresholds and hysteresis windows."""

    queue_ratio: float = 0.80
    queue_sustain_seconds: float = 30.0
    light_p95_ms: float = 1500.0
    light_sustain_seconds: float = 60.0
    vram_ratio: float = 0.90
    gpu_temperature_c: float = 83.0
    decode_error_ratio: float = 0.05
    outbox_age_seconds: float = 300.0
    escalation_seconds: float = 60.0
    recovery_seconds: float = 300.0
    recovery_step_seconds: float = 60.0
    base_light_fps: float = 1.0
    base_incident_frames: int = 8
    base_incident_pixels: int = 384
    base_incident_tokens: int = 220

    def __post_init__(self) -> None:
        if not 0.0 < self.queue_ratio <= 1.0:
            raise LadderConfigError("queue_ratio must be in (0, 1]")
        if not 0.0 < self.vram_ratio <= 1.0:
            raise LadderConfigError("vram_ratio must be in (0, 1]")
        if not 0.0 < self.decode_error_ratio <= 1.0:
            raise LadderConfigError("decode_error_ratio must be in (0, 1]")
        if self.light_p95_ms <= 0 or self.outbox_age_seconds <= 0:
            raise LadderConfigError("latency and outbox thresholds must be positive")
        if self.gpu_temperature_c <= 0:
            raise LadderConfigError("gpu_temperature_c must be positive")
        for name in (
            "queue_sustain_seconds",
            "light_sustain_seconds",
            "escalation_seconds",
            "recovery_seconds",
            "recovery_step_seconds",
        ):
            if getattr(self, name) < 0:
                raise LadderConfigError(f"{name} must be non-negative")
        if self.base_light_fps <= 0:
            raise LadderConfigError("base_light_fps must be positive")
        if self.base_incident_frames < 1 or self.base_incident_pixels < 64:
            raise LadderConfigError("base incident shape is invalid")
        if self.base_incident_tokens < 1:
            raise LadderConfigError("base_incident_tokens must be >= 1")

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> "LadderThresholds":
        env = os.environ if environ is None else environ

        def ratio(key: str, default: float) -> float:
            return _env_float(env, key, default, low=1e-6, high=1.0)

        base = cls()
        return cls(
            queue_ratio=ratio("DEGRADATION_QUEUE_RATIO", base.queue_ratio),
            queue_sustain_seconds=_env_float(
                env,
                "DEGRADATION_QUEUE_SUSTAIN_SECONDS",
                base.queue_sustain_seconds,
                low=0.0,
                high=3600.0,
            ),
            light_p95_ms=_env_float(
                env, "DEGRADATION_LIGHT_P95_MS", base.light_p95_ms, low=1.0, high=600_000.0
            ),
            light_sustain_seconds=_env_float(
                env,
                "DEGRADATION_LIGHT_SUSTAIN_SECONDS",
                base.light_sustain_seconds,
                low=0.0,
                high=3600.0,
            ),
            vram_ratio=ratio("DEGRADATION_VRAM_RATIO", base.vram_ratio),
            gpu_temperature_c=_env_float(
                env,
                "DEGRADATION_GPU_TEMP_C",
                base.gpu_temperature_c,
                low=1.0,
                high=120.0,
            ),
            decode_error_ratio=ratio(
                "DEGRADATION_DECODE_ERROR_RATIO", base.decode_error_ratio
            ),
            outbox_age_seconds=_env_float(
                env,
                "DEGRADATION_OUTBOX_AGE_SECONDS",
                base.outbox_age_seconds,
                low=1.0,
                high=86_400.0,
            ),
            escalation_seconds=_env_float(
                env,
                "DEGRADATION_ESCALATION_SECONDS",
                base.escalation_seconds,
                low=0.0,
                high=3600.0,
            ),
            recovery_seconds=_env_float(
                env,
                "DEGRADATION_RECOVERY_SECONDS",
                base.recovery_seconds,
                low=0.0,
                high=86_400.0,
            ),
            recovery_step_seconds=_env_float(
                env,
                "DEGRADATION_RECOVERY_STEP_SECONDS",
                base.recovery_step_seconds,
                low=0.0,
                high=3600.0,
            ),
            base_light_fps=_env_float(
                env, "DEGRADATION_BASE_LIGHT_FPS", base.base_light_fps, low=0.01, high=60.0
            ),
        )


@dataclass(frozen=True, slots=True)
class WorkloadShape:
    """Effective workload at one ladder level."""

    vlm_fruit: bool = True
    sam_fruit: bool = True
    sam_interval_multiplier: int = 1
    sam_reuse_mask: bool = False
    incident_periodic: bool = True
    incident_trigger: bool = True
    incident_frames: int = 8
    incident_pixels: int = 384
    incident_tokens: int = 220
    light_fps_scale: float = 1.0
    previews: bool = True

    def validate(self, *, level: int) -> None:
        if not self.incident_trigger:
            raise LadderConfigError(f"level {level}: trigger incident must stay enabled")
        if self.light_fps_scale <= 0:
            raise LadderConfigError(f"level {level}: light FPS scale must stay positive")
        if self.sam_interval_multiplier < 1:
            raise LadderConfigError(f"level {level}: SAM interval multiplier must be >= 1")


@dataclass(frozen=True, slots=True)
class DegradationStep:
    level: int
    name: str
    reason: str
    shape: WorkloadShape


def _steps() -> tuple[DegradationStep, ...]:
    base = WorkloadShape()
    shapes: list[WorkloadShape] = [base]
    shapes.append(replace(base, vlm_fruit=False))
    shapes.append(
        replace(shapes[-1], sam_interval_multiplier=2, sam_reuse_mask=True)
    )
    shapes.append(replace(shapes[-1], incident_periodic=False))
    shapes.append(
        replace(shapes[-1], incident_frames=4, incident_pixels=256, incident_tokens=120)
    )
    shapes.append(replace(shapes[-1], light_fps_scale=0.5))
    shapes.append(replace(shapes[-1], previews=False))

    names = (
        ("normal", "none"),
        ("stop_fruit_vlm", "fruit_vlm_stopped"),
        ("reduce_sam_fruit", "sam_fruit_reduced"),
        ("stop_periodic_incident", "incident_periodic_stopped"),
        ("reduce_incident_shape", "incident_shape_reduced"),
        ("reduce_light_fps", "light_fps_reduced"),
        ("drop_previews", "previews_dropped"),
    )
    if len(names) != LEVEL_MAX + 1 or len(shapes) != LEVEL_MAX + 1:
        raise LadderConfigError("ladder must define exactly LEVEL_MAX + 1 steps")
    steps: list[DegradationStep] = []
    for level, (name, reason) in enumerate(names):
        shapes[level].validate(level=level)
        steps.append(
            DegradationStep(level=level, name=name, reason=reason, shape=shapes[level])
        )
    return tuple(steps)


STEPS: tuple[DegradationStep, ...] = _steps()


@dataclass(frozen=True, slots=True)
class Trigger:
    """One breaching rule and the minimum level it can justify."""

    rule: str
    value: float
    required_level: int

    def to_dict(self) -> dict[str, object]:
        return {
            "rule": self.rule,
            "value": self.value,
            "required_level": self.required_level,
        }


# Each rule maps to the first level that actually relieves the pressure.
# The engine still walks one level at a time, so the order stays observable.
_REQUIRED_LEVEL: Mapping[str, int] = {
    TRIGGER_QUEUE: 1,
    TRIGGER_LIGHT: 1,
    TRIGGER_VRAM: 1,
    TRIGGER_GPU_TEMP: 2,
    TRIGGER_DECODE: 5,
    TRIGGER_OUTBOX: 1,
}

_SUSTAIN_SECONDS: Mapping[str, str] = {
    TRIGGER_QUEUE: "queue_sustain_seconds",
    TRIGGER_LIGHT: "light_sustain_seconds",
}


@dataclass(frozen=True, slots=True)
class LadderDecision:
    level: int
    step: DegradationStep
    reason: str
    triggers: tuple[Trigger, ...]
    changed: bool
    since: float

    def to_dict(self) -> dict[str, object]:
        return {
            "level": self.level,
            "name": self.step.name,
            "reason": self.reason,
            "changed": self.changed,
            "since": self.since,
            "triggers": [
                {
                    "rule": item.rule,
                    "value": item.value,
                    "required_level": item.required_level,
                }
                for item in self.triggers
            ],
        }


class LadderEngine:
    """Ordered escalation with hysteresis. One instance per process."""

    def __init__(self, thresholds: LadderThresholds | None = None) -> None:
        self.thresholds = thresholds or LadderThresholds()
        self.level = 0
        self.since = 0.0
        self.history: list[dict[str, object]] = []
        self._active: dict[str, float] = {}
        self._last_breach: float | None = None
        self._last_change = 0.0
        self._initialized = False
        self._last_signals: Mapping[str, float | None] = {}

    # -- signal evaluation ------------------------------------------------
    def breaches(self, signals: Mapping[str, float | None]) -> tuple[Trigger, ...]:
        t = self.thresholds
        rules: list[Trigger] = []

        def add(rule: str, value: float | None, threshold: float) -> None:
            if value is None:
                return
            if float(value) > threshold:
                rules.append(
                    Trigger(rule=rule, value=float(value), required_level=_REQUIRED_LEVEL[rule])
                )

        add(TRIGGER_QUEUE, signals.get(TRIGGER_QUEUE), t.queue_ratio)
        add(TRIGGER_LIGHT, signals.get(TRIGGER_LIGHT), t.light_p95_ms)
        add(TRIGGER_VRAM, signals.get(TRIGGER_VRAM), t.vram_ratio)
        add(TRIGGER_GPU_TEMP, signals.get(TRIGGER_GPU_TEMP), t.gpu_temperature_c)
        add(TRIGGER_DECODE, signals.get(TRIGGER_DECODE), t.decode_error_ratio)
        add(TRIGGER_OUTBOX, signals.get(TRIGGER_OUTBOX), t.outbox_age_seconds)
        return tuple(rules)

    def _sustained(self, now: float) -> tuple[Trigger, ...]:
        kept: list[Trigger] = []
        current = self.breaches(self._last_signals)
        for trigger in current:
            since = self._active.get(trigger.rule, now)
            window_name = _SUSTAIN_SECONDS.get(trigger.rule)
            window = getattr(self.thresholds, window_name) if window_name else 0.0
            if now - since >= window:
                kept.append(trigger)
        return tuple(kept)

    # -- observation ------------------------------------------------------
    def observe(
        self, signals: Mapping[str, float | None], *, now: float
    ) -> LadderDecision:
        if not self._initialized:
            self._initialized = True
            self.since = now
            self._last_change = now

        self._last_signals = dict(signals)
        current = self.breaches(signals)
        active_rules = {item.rule for item in current}
        for rule in list(self._active):
            if rule not in active_rules:
                self._active.pop(rule, None)
        for rule in active_rules:
            self._active.setdefault(rule, now)

        previous = self.level
        changed = False

        if current:
            self._last_breach = now
            sustained = self._sustained(now)
            if sustained:
                top = max(sustained, key=lambda item: item.required_level)
                oldest = min(self._active.get(item.rule, now) for item in sustained)
                if self.thresholds.escalation_seconds > 0:
                    extra = int((now - oldest) / self.thresholds.escalation_seconds)
                else:
                    extra = LEVEL_MAX
                required = min(LEVEL_MAX, top.required_level + extra)
                if self.level < required:
                    first_move = self.level == 0
                    ready = now - self._last_change >= self.thresholds.escalation_seconds
                    if first_move or ready:
                        self.level += 1
                        changed = True
        else:
            if (
                self._last_breach is not None
                and self.level > 0
                and now - self._last_breach >= self.thresholds.recovery_seconds
                and now - self._last_change >= self.thresholds.recovery_step_seconds
            ):
                self.level -= 1
                changed = True

        if changed:
            self._last_change = now
            self.since = now
            self.history.append(
                {
                    "at": now,
                    "from": previous,
                    "to": self.level,
                    "reason": STEPS[self.level].reason if self.level else "recovered",
                }
            )
            if len(self.history) > 50:
                self.history = self.history[-50:]

        sustained = self._sustained(now) if current else ()
        reason = "recovered" if not current and self.level else "none"
        if sustained:
            reason = STEPS[self.level].reason if self.level else "none"
            top = max(sustained, key=lambda item: item.required_level)
            if self.level >= top.required_level:
                reason = top.rule
        return LadderDecision(
            level=self.level,
            step=STEPS[self.level],
            reason=reason,
            triggers=tuple(current),
            changed=changed,
            since=self.since,
        )

    def reset(self, *, now: float, reason: str = "operator_rollback") -> LadderDecision:
        """One-step rollback to the base workload."""

        previous = self.level
        self.level = 0
        self._active.clear()
        self._last_breach = None
        self._last_signals = {}
        self._last_change = now
        self.since = now
        if previous:
            self.history.append({"at": now, "from": previous, "to": 0, "reason": reason})
        return LadderDecision(
            level=0,
            step=STEPS[0],
            reason=reason,
            triggers=(),
            changed=previous != 0,
            since=self.since,
        )
