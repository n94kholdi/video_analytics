"""Environment-backed settings for the central scheduler (S3).

The scheduler is off by default. The legacy in-process fruit loop keeps
running until ``VIDEO_ANALYTICS_SCHEDULER_ENABLED`` is set, so enabling the
new path is a deploy decision, not a code decision.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

_BACKENDS = frozenset({"memory", "sqlite", "postgres"})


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


def _non_negative_float(value: str | None, default: float) -> float:
    parsed = _float(value, default)
    return parsed if parsed >= 0 else default


@dataclass(frozen=True, slots=True)
class SchedulerSettings:
    """Lease, jitter, and capacity limits for the central scheduler."""

    enabled: bool = False
    backend: str = "sqlite"
    owner_id: str = ""
    sqlite_path: str = "data/scheduler.sqlite3"
    database_url: str | None = None
    auto_schema: bool = False
    lease_seconds: float = 90.0
    heartbeat_seconds: float = 30.0
    tick_interval_seconds: float = 1.0
    jitter_window_seconds: float = 60.0
    jitter_ratio: float = 0.1
    max_in_flight: int = 8
    max_claims_per_tick: int = 64
    max_lateness_ratio: float = 0.5
    job_timeout_seconds: float = 300.0
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.backend not in _BACKENDS:
            raise ValueError(f"unknown scheduler backend {self.backend!r}")
        if self.lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        if not 0 < self.heartbeat_seconds < self.lease_seconds:
            raise ValueError("heartbeat_seconds must be in (0, lease_seconds)")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")
        if self.max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")
        if not 0 < self.max_lateness_ratio <= 1:
            raise ValueError("max_lateness_ratio must be in (0, 1]")

    @property
    def max_lateness_seconds_base(self) -> float:
        """Deadline slack for one job, before the interval is known."""

        return self.lease_seconds

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> "SchedulerSettings":
        env = os.environ if environ is None else environ
        database_url = (
            env.get("ANALYTICS_DATABASE_URL") or env.get("DATABASE_URL") or None
        )
        backend = (env.get("VIDEO_ANALYTICS_SCHEDULER_BACKEND") or "").strip().lower()
        if backend not in _BACKENDS:
            backend = "postgres" if database_url else "sqlite"
        lease_seconds = _positive_float(env.get("VIDEO_ANALYTICS_SCHEDULER_LEASE_SECONDS"), 90.0)
        heartbeat = _positive_float(
            env.get("VIDEO_ANALYTICS_SCHEDULER_HEARTBEAT_SECONDS"), lease_seconds / 3.0
        )
        if heartbeat >= lease_seconds:
            heartbeat = lease_seconds / 3.0
        owner = (env.get("VIDEO_ANALYTICS_SCHEDULER_OWNER") or "").strip() or (
            f"{os.uname().nodename}:{os.getpid()}"
        )
        return cls(
            enabled=_flag(env.get("VIDEO_ANALYTICS_SCHEDULER_ENABLED"), False),
            backend=backend,
            owner_id=owner,
            sqlite_path=(
                env.get("VIDEO_ANALYTICS_SCHEDULER_SQLITE_PATH") or "data/scheduler.sqlite3"
            ),
            database_url=database_url,
            auto_schema=_flag(env.get("VIDEO_ANALYTICS_SCHEDULER_AUTO_SCHEMA"), False),
            lease_seconds=lease_seconds,
            heartbeat_seconds=heartbeat,
            tick_interval_seconds=_positive_float(
                env.get("VIDEO_ANALYTICS_SCHEDULER_TICK_SECONDS"), 1.0
            ),
            jitter_window_seconds=_non_negative_float(
                env.get("VIDEO_ANALYTICS_SCHEDULER_JITTER_SECONDS"), 60.0
            ),
            jitter_ratio=_float(env.get("VIDEO_ANALYTICS_SCHEDULER_JITTER_RATIO"), 0.1),
            max_in_flight=_positive_int(
                env.get("VIDEO_ANALYTICS_SCHEDULER_MAX_IN_FLIGHT"), 8
            ),
            max_claims_per_tick=_positive_int(
                env.get("VIDEO_ANALYTICS_SCHEDULER_MAX_CLAIMS_PER_TICK"), 64
            ),
            max_lateness_ratio=_float(
                env.get("VIDEO_ANALYTICS_SCHEDULER_MAX_LATENESS_RATIO"), 0.5
            ),
            job_timeout_seconds=_positive_float(
                env.get("VIDEO_ANALYTICS_SCHEDULER_JOB_TIMEOUT_SECONDS"), 300.0
            ),
            max_attempts=_positive_int(env.get("VIDEO_ANALYTICS_SCHEDULER_MAX_ATTEMPTS"), 3),
        )


def scheduler_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return _flag(env.get("VIDEO_ANALYTICS_SCHEDULER_ENABLED"), False)
