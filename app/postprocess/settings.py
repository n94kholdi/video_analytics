"""Config-driven incident cadence and trigger thresholds (S4).

Defaults match PLANNING section 7.2. Every value is overridable by a YAML
``incident:`` block (the same shape as ``configs/default.yaml`` in the plan) or
by an environment variable, so a server with less GPU capacity can disable the
trigger without a code change.

The trigger switch is the load switch: ``enabled=false`` means the engine
evaluates nothing and enqueues nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from app.scheduler.cadence import JitterPolicy, next_due

_TRIGGER_PREFIX = "VIDEO_ANALYTICS_INCIDENT_TRIGGER_"
_PERIODIC_PREFIX = "VIDEO_ANALYTICS_INCIDENT_PERIODIC_"
_CONFIG_ENV = "VIDEO_ANALYTICS_INCIDENT_CONFIG"


def _flag(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _positive(value: float, default: float) -> float:
    return value if value > 0 else default


@dataclass(frozen=True, slots=True)
class PeriodicSettings:
    """Periodic incident pass: every 120 seconds per monitoring camera."""

    enabled: bool = True
    interval_seconds: float = 120.0
    jitter_ratio: float = 0.1
    jitter_window_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.interval_seconds <= 0:
            raise ValueError("incident.periodic.interval_seconds must be > 0")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("incident.periodic.jitter_ratio must be in [0, 1)")

    @property
    def jitter(self) -> JitterPolicy:
        return JitterPolicy(
            window_seconds=self.jitter_window_seconds, ratio=self.jitter_ratio
        )

    def next_due(self, camera_id: str, now: float) -> float | None:
        """One future periodic slot, phase and jitter from the S3 scheduler."""

        if not self.enabled:
            return None
        return next_due(
            camera_id, self.interval_seconds, now, policy=self.jitter, phase=True
        )


@dataclass(frozen=True, slots=True)
class TriggerSettings:
    """Trigger incident pass: repeat every 30 seconds until the area is clear."""

    enabled: bool = True
    repeat_seconds: float = 30.0
    people_count_threshold: int = 8
    proximity_ratio_threshold: float = 0.35
    proximity_distance_ratio: float = 0.08
    clear_after_seconds: float = 60.0
    global_jobs_per_minute: int = 30
    queue_overflow_threshold: int | None = None
    anomaly_enabled: bool = True
    rule_cooldown_seconds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.repeat_seconds <= 0:
            raise ValueError("incident.trigger.repeat_seconds must be > 0")
        if self.clear_after_seconds < 0:
            raise ValueError("incident.trigger.clear_after_seconds must be >= 0")
        if self.people_count_threshold < 1:
            raise ValueError("incident.trigger.people_count_threshold must be >= 1")
        if not 0 <= self.proximity_ratio_threshold <= 1:
            raise ValueError(
                "incident.trigger.proximity_ratio_threshold must be in [0, 1]"
            )
        if not 0 < self.proximity_distance_ratio <= 1:
            raise ValueError(
                "incident.trigger.proximity_distance_ratio must be in (0, 1]"
            )
        if self.global_jobs_per_minute < 1:
            raise ValueError("incident.trigger.global_jobs_per_minute must be >= 1")
        if self.queue_overflow_threshold is not None and self.queue_overflow_threshold < 1:
            raise ValueError("incident.trigger.queue_overflow_threshold must be >= 1")
        for rule_id, cooldown in self.rule_cooldown_seconds.items():
            if cooldown < 0:
                raise ValueError(f"incident.trigger.rule_cooldown.{rule_id} must be >= 0")
        object.__setattr__(
            self,
            "rule_cooldown_seconds",
            MappingProxyType(dict(self.rule_cooldown_seconds)),
        )

    def rule_cooldown(self, rule_id: str, default_seconds: float) -> float:
        """Per-rule cooldown, defaulting to the repeat interval."""

        return float(self.rule_cooldown_seconds.get(rule_id, default_seconds))


@dataclass(frozen=True, slots=True)
class IncidentSettings:
    """Whole incident trigger mode plus its cadence."""

    periodic: PeriodicSettings = field(default_factory=PeriodicSettings)
    trigger: TriggerSettings = field(default_factory=TriggerSettings)
    ttl_ms: int = 60_000
    site_id: str = "site-default"

    @property
    def enabled(self) -> bool:
        return self.trigger.enabled

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "IncidentSettings":
        """Read the ``incident:`` block. Unknown keys are rejected."""

        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("incident config must be a mapping")
        unknown = set(raw) - {"periodic", "trigger", "ttl_ms", "site_id"}
        if unknown:
            raise ValueError(f"unknown incident keys: {sorted(unknown)}")
        periodic_raw = raw.get("periodic") or {}
        trigger_raw = raw.get("trigger") or {}
        if not isinstance(periodic_raw, Mapping) or not isinstance(trigger_raw, Mapping):
            raise ValueError("incident.periodic and incident.trigger must be mappings")
        return cls(
            periodic=_periodic_from_mapping(periodic_raw),
            trigger=_trigger_from_mapping(trigger_raw),
            ttl_ms=int(raw.get("ttl_ms", 60_000)),
            site_id=str(raw.get("site_id", "site-default")),
        )

    @classmethod
    def from_environ(
        cls, environ: Mapping[str, str] | None = None
    ) -> "IncidentSettings":
        env = os.environ if environ is None else environ
        settings = cls()
        path = (env.get(_CONFIG_ENV) or "").strip()
        if path:
            settings = cls.from_mapping(_read_yaml(Path(path).expanduser()))
        return _apply_environment(settings, env)

    def with_trigger_disabled(self) -> "IncidentSettings":
        return replace(self, trigger=replace(self.trigger, enabled=False))


def _periodic_from_mapping(raw: Mapping[str, Any]) -> PeriodicSettings:
    defaults = PeriodicSettings()
    return PeriodicSettings(
        enabled=bool(raw.get("enabled", defaults.enabled)),
        interval_seconds=float(raw.get("interval_seconds", defaults.interval_seconds)),
        jitter_ratio=float(raw.get("jitter_ratio", defaults.jitter_ratio)),
        jitter_window_seconds=float(
            raw.get("jitter_window_seconds", defaults.jitter_window_seconds)
        ),
    )


def _trigger_from_mapping(raw: Mapping[str, Any]) -> TriggerSettings:
    defaults = TriggerSettings()
    thresholds = raw.get("queue_overflow_threshold", defaults.queue_overflow_threshold)
    cooldowns = raw.get("rule_cooldown_seconds", {})
    if not isinstance(cooldowns, Mapping):
        raise ValueError("incident.trigger.rule_cooldown_seconds must be a mapping")
    return TriggerSettings(
        enabled=bool(raw.get("enabled", defaults.enabled)),
        repeat_seconds=float(raw.get("repeat_seconds", defaults.repeat_seconds)),
        people_count_threshold=int(
            raw.get("people_count_threshold", defaults.people_count_threshold)
        ),
        proximity_ratio_threshold=float(
            raw.get("proximity_ratio_threshold", defaults.proximity_ratio_threshold)
        ),
        proximity_distance_ratio=float(
            raw.get("proximity_distance_ratio", defaults.proximity_distance_ratio)
        ),
        clear_after_seconds=float(
            raw.get("clear_after_seconds", defaults.clear_after_seconds)
        ),
        global_jobs_per_minute=int(
            raw.get("global_jobs_per_minute", defaults.global_jobs_per_minute)
        ),
        queue_overflow_threshold=None if thresholds is None else int(thresholds),
        anomaly_enabled=bool(raw.get("anomaly_enabled", defaults.anomaly_enabled)),
        rule_cooldown_seconds={str(k): float(v) for k, v in cooldowns.items()},
    )


def _read_yaml(path: Path) -> Mapping[str, Any] | None:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"incident config unreadable: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"incident config invalid: {path}: {exc}") from exc
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("incident config root must be a mapping")
    # Accept either a full document with an ``incident:`` block or the block.
    block = raw.get("incident", raw)
    return block if isinstance(block, Mapping) else None


def _apply_environment(
    settings: IncidentSettings, env: Mapping[str, str]
) -> IncidentSettings:
    periodic = settings.periodic
    trigger = settings.trigger
    periodic_updates: dict[str, Any] = {}
    trigger_updates: dict[str, Any] = {}

    if (value := env.get(_PERIODIC_PREFIX + "ENABLED")) is not None:
        periodic_updates["enabled"] = _flag(value, periodic.enabled)
    if value := env.get(_PERIODIC_PREFIX + "INTERVAL_SECONDS"):
        periodic_updates["interval_seconds"] = _positive(
            _float(value, periodic.interval_seconds), periodic.interval_seconds
        )
    if value := env.get(_PERIODIC_PREFIX + "JITTER_RATIO"):
        periodic_updates["jitter_ratio"] = _float(value, periodic.jitter_ratio)

    if (value := env.get(_TRIGGER_PREFIX + "ENABLED")) is not None:
        trigger_updates["enabled"] = _flag(value, trigger.enabled)
    numeric_trigger = {
        "REPEAT_SECONDS": ("repeat_seconds", float),
        "PEOPLE_COUNT_THRESHOLD": ("people_count_threshold", int),
        "PROXIMITY_RATIO_THRESHOLD": ("proximity_ratio_threshold", float),
        "PROXIMITY_DISTANCE_RATIO": ("proximity_distance_ratio", float),
        "CLEAR_AFTER_SECONDS": ("clear_after_seconds", float),
        "GLOBAL_JOBS_PER_MINUTE": ("global_jobs_per_minute", int),
    }
    for suffix, (attribute, caster) in numeric_trigger.items():
        value = env.get(_TRIGGER_PREFIX + suffix)
        if value is None:
            continue
        default = getattr(trigger, attribute)
        try:
            parsed = caster(value) if caster is int else _float(value, float(default))
        except ValueError:
            continue
        trigger_updates[attribute] = parsed
    if value := env.get(_TRIGGER_PREFIX + "QUEUE_OVERFLOW_THRESHOLD"):
        trigger_updates["queue_overflow_threshold"] = _int(
            value, trigger.queue_overflow_threshold or 0
        ) or None
    if (value := env.get(_TRIGGER_PREFIX + "ANOMALY_ENABLED")) is not None:
        trigger_updates["anomaly_enabled"] = _flag(value, trigger.anomaly_enabled)

    return replace(
        settings,
        periodic=replace(periodic, **periodic_updates),
        trigger=replace(trigger, **trigger_updates),
    )
