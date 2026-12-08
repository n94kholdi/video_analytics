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
    """S3 made the loop opt-in; S5 removed it. This process has no loop at all."""

    root = pathlib.Path(__file__).resolve().parents[3]
    app = root / "Tarebar-Smart-Monitoring-Platform" / "src"
    source = app / "instrumentation.ts"
    if not source.exists():
        pytest.skip("Next.js app is not present in this checkout")
    text = source.read_text(encoding="utf-8")
    assert "fruitSamplingService" not in text
    assert "setTimeout(loop" not in text
    assert "video_analytics scheduler" in text

    # The manual route enqueues a run; it must not await a model.
    run_route = app / "app" / "api" / "fruit-sampling" / "run" / "route.ts"
    route_text = run_route.read_text(encoding="utf-8")
    assert "maxDuration = 600" not in route_text
    assert "executeSamplingRun" not in route_text
    assert "status: 202" in route_text
    assert "runNow(" in route_text

    # The in-process tick endpoint is gone.
    assert not (app / "app" / "api" / "fruit-sampling" / "tick").exists()
