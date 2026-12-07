"""Feature flag: the scheduler is off unless explicitly enabled."""

from __future__ import annotations

import pathlib

import pytest

from app.scheduler.runtime import build_scheduler, build_store, scheduler_enabled
from app.scheduler.settings import SchedulerSettings


def test_scheduler_is_disabled_by_default() -> None:
    assert scheduler_enabled({}) is False
    assert build_scheduler(environ={}) is None


def test_false_values_keep_the_legacy_path(tmp_path: pathlib.Path) -> None:
    for value in ("false", "0", "no", "off", ""):
        environ = {
            "VIDEO_ANALYTICS_SCHEDULER_ENABLED": value,
            "VIDEO_ANALYTICS_SCHEDULER_SQLITE_PATH": str(tmp_path / "s.sqlite3"),
        }
        assert build_scheduler(environ=environ) is None


def test_enabled_flag_builds_the_scheduler(tmp_path: pathlib.Path) -> None:
    environ = {
        "VIDEO_ANALYTICS_SCHEDULER_ENABLED": "true",
        "VIDEO_ANALYTICS_SCHEDULER_BACKEND": "sqlite",
        "VIDEO_ANALYTICS_SCHEDULER_SQLITE_PATH": str(tmp_path / "s.sqlite3"),
        "VIDEO_ANALYTICS_SCHEDULER_AUTO_SCHEMA": "true",
        "VIDEO_ANALYTICS_SCHEDULER_MAX_IN_FLIGHT": "6",
    }
    scheduler = build_scheduler(lambda job: None, environ=environ)
    assert scheduler is not None
    assert scheduler.settings.max_in_flight == 6
    assert scheduler.settings.lease_seconds == 90.0
    assert scheduler.settings.jitter_window_seconds == 60.0
    assert scheduler.status()["enabled"] is True
    close = getattr(scheduler.store, "close", None)
    if close is not None:
        close()


def test_settings_require_heartbeat_below_lease() -> None:
    with pytest.raises(ValueError):
        SchedulerSettings(lease_seconds=10.0, heartbeat_seconds=10.0)
    with pytest.raises(ValueError):
        SchedulerSettings(max_in_flight=0)


def test_postgres_backend_needs_a_dsn() -> None:
    with pytest.raises(RuntimeError):
        build_store(
            SchedulerSettings(
                enabled=True, backend="postgres", database_url=None
            )
        )


def test_nextjs_loop_is_not_the_default_scheduler() -> None:
    root = pathlib.Path(__file__).resolve().parents[3]
    source = root / "Tarebar-Smart-Monitoring-Platform" / "src" / "instrumentation.ts"
    if not source.exists():
        pytest.skip("Next.js app is not present in this checkout")
    text = source.read_text(encoding="utf-8")
    assert "FRUIT_SAMPLING_SCHEDULER !== 'true'" in text
    assert "?? 1)" not in text, "tick limit default must not be 1"
    assert "?? 10)" in text
