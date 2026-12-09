"""Environment-backed settings for the fruit sampler (S5).

Every number is overridable without a code change. The sampler is off unless
``VIDEO_ANALYTICS_FRUIT_SCHEDULER_ENABLED`` is true, so the legacy Next.js tick
keeps its old behaviour until a deploy flips the switch.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

_BACKENDS = frozenset({"memory", "sqlite", "postgres"})
_STAGE_MODES = frozenset(
    {"sequential_resident", "parallel_resident", "sequential_release"}
)


def _flag(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _positive_float(value: str | None, default: float) -> float:
    parsed = _float(value, default)
    return parsed if parsed > 0 else default


def _positive_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def _non_negative_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


@dataclass(frozen=True, slots=True)
class FruitSettings:
    """Cadence, isolation, and durability limits for the fruit sampler."""

    enabled: bool = False
    backend: str = "sqlite"
    database_url: str | None = None
    sqlite_path: str = "data/fruit.sqlite3"
    auto_schema: bool = False
    artifact_root: str = "data/fruit-artifacts"
    sweep_interval_seconds: float = 15.0
    max_claims_per_tick: int = 16
    jitter_ratio: float = 0.1
    jitter_window_seconds: float = 60.0
    max_in_flight: int = 4
    stage_timeout_seconds: float = 300.0
    stale_after_seconds: float = 900.0
    max_attempts: int = 2
    manual_reserved_slots: int = 1
    manual_jobs_per_minute: int = 10
    site_id: str = "site:default"
    sam_model_id: str = "sam-vit-b"
    quality_model_id: str = "qwen2.5-vl-3b"
    sam_base_url: str = "http://localhost:8010"
    analytics_base_url: str = "http://localhost:8000"
    platform_base_url: str = "http://localhost:3000"
    finisher_secret: str = ""
    stage_mode: str = "sequential_resident"

    def __post_init__(self) -> None:
        if self.backend not in _BACKENDS:
            raise ValueError(f"unknown fruit backend {self.backend!r}")
        if self.stage_mode not in _STAGE_MODES:
            raise ValueError(
                f"unknown fruit stage mode {self.stage_mode!r}; "
                f"expected one of {_STAGE_MODES}"
            )
        if self.max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")
        if not 0 <= self.manual_reserved_slots < self.max_in_flight:
            raise ValueError("manual_reserved_slots must be in [0, max_in_flight)")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")
        if self.max_claims_per_tick < 1:
            raise ValueError("max_claims_per_tick must be >= 1")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.stale_after_seconds <= self.stage_timeout_seconds:
            raise ValueError(
                "stale_after_seconds must exceed stage_timeout_seconds, "
                "otherwise a slow stage is declared dead while it still runs"
            )

    @property
    def scheduled_slots(self) -> int:
        """Slots the scheduled sweep may fill; manual keeps its reserve."""

        return self.max_in_flight - self.manual_reserved_slots

    @property
    def parallel_stages(self) -> bool:
        """Run SAM count and Qwen quality on the same crop at the same time."""

        return self.stage_mode == "parallel_resident"

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> "FruitSettings":
        env = os.environ if environ is None else environ

        def get(name: str) -> str | None:
            return env.get(f"VIDEO_ANALYTICS_FRUIT_{name}")

        database_url = get("DATABASE_URL")
        return cls(
            enabled=_flag(get("SCHEDULER_ENABLED"), False),
            backend=(get("BACKEND") or "sqlite").strip().lower(),
            database_url=database_url,
            sqlite_path=get("SQLITE_PATH") or "data/fruit.sqlite3",
            auto_schema=_flag(get("AUTO_SCHEMA"), False),
            artifact_root=get("ARTIFACT_ROOT") or "data/fruit-artifacts",
            sweep_interval_seconds=_positive_float(get("SWEEP_INTERVAL_SECONDS"), 15.0),
            max_claims_per_tick=_positive_int(get("MAX_CLAIMS_PER_TICK"), 16),
            jitter_ratio=_float(get("JITTER_RATIO"), 0.1),
            jitter_window_seconds=_positive_float(get("JITTER_WINDOW_SECONDS"), 60.0),
            max_in_flight=_positive_int(get("MAX_IN_FLIGHT"), 4),
            stage_timeout_seconds=_positive_float(get("STAGE_TIMEOUT_SECONDS"), 300.0),
            stale_after_seconds=_positive_float(get("STALE_AFTER_SECONDS"), 900.0),
            max_attempts=_positive_int(get("MAX_ATTEMPTS"), 2),
            manual_reserved_slots=_non_negative_int(get("MANUAL_RESERVED_SLOTS"), 1),
            manual_jobs_per_minute=_positive_int(get("MANUAL_JOBS_PER_MINUTE"), 10),
            site_id=get("SITE_ID") or "site:default",
            sam_model_id=get("SAM_MODEL_ID") or "sam-vit-b",
            quality_model_id=get("QUALITY_MODEL_ID") or "qwen2.5-vl-3b",
            sam_base_url=(get("SAM_BASE_URL") or "http://localhost:8010").rstrip("/"),
            analytics_base_url=(get("ANALYTICS_BASE_URL") or "http://localhost:8000").rstrip("/"),
            platform_base_url=(get("PLATFORM_BASE_URL") or "http://localhost:3000").rstrip("/"),
            finisher_secret=get("FINISHER_SECRET") or "",
            stage_mode=(
                env.get("FRUIT_SAMPLING_MODE") or "sequential_resident"
            ).strip().lower(),
        )
