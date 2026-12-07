"""Feature-flagged scheduler runtime.

``VIDEO_ANALYTICS_SCHEDULER_ENABLED`` is the single switch. When it is unset
or false, ``scheduler_runtime.start()`` returns ``None`` and nothing in the
current API path changes: the legacy supervisor and the legacy Next.js tick
keep running exactly as before.

The runtime never installs a handler by itself. A caller supplies one, so a
scheduler with no registered work cannot silently mark fruit jobs done.
"""

from __future__ import annotations

import logging
import os
from typing import Mapping

from app.scheduler.lease import LeaseStore
from app.scheduler.metrics import DEFAULT_SCHEDULER_METRICS, SchedulerMetrics
from app.scheduler.service import JobHandler, Scheduler
from app.scheduler.settings import SchedulerSettings
from app.scheduler.store import InMemoryLeaseStore, SqlLeaseStore

logger = logging.getLogger(__name__)


def build_store(settings: SchedulerSettings) -> LeaseStore:
    if settings.backend == "memory":
        return InMemoryLeaseStore()
    if settings.backend == "postgres":
        if not settings.database_url:
            raise RuntimeError(
                "scheduler backend 'postgres' requires ANALYTICS_DATABASE_URL"
            )
        return SqlLeaseStore(
            settings.database_url, dialect="postgres", auto_schema=settings.auto_schema
        )
    return SqlLeaseStore(
        settings.sqlite_path, dialect="sqlite", auto_schema=settings.auto_schema
    )


def build_scheduler(
    handler: JobHandler | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    metrics: SchedulerMetrics | None = None,
    pool_caps: Mapping[str, int] | None = None,
) -> Scheduler | None:
    settings = SchedulerSettings.from_environ(environ)
    if not settings.enabled:
        return None
    store = build_store(settings)
    logger.info(
        "scheduler enabled backend=%s owner=%s lease=%.1fs max_in_flight=%d",
        settings.backend,
        settings.owner_id,
        settings.lease_seconds,
        settings.max_in_flight,
    )
    return Scheduler(
        store,
        settings,
        handler,
        metrics=metrics or DEFAULT_SCHEDULER_METRICS,
        pool_caps=pool_caps,
    )


class SchedulerRuntime:
    """Holds the optional scheduler instance for the API lifespan."""

    def __init__(self) -> None:
        self.scheduler: Scheduler | None = None

    def start(
        self,
        handler: JobHandler | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> Scheduler | None:
        if self.scheduler is not None:
            return self.scheduler
        scheduler = build_scheduler(handler, environ=environ)
        if scheduler is None:
            return None
        scheduler.start()
        self.scheduler = scheduler
        return scheduler

    def stop(self) -> None:
        if self.scheduler is None:
            return
        self.scheduler.stop()
        self.scheduler = None

    def status(self) -> dict[str, object]:
        if self.scheduler is None:
            return {"enabled": False}
        return self.scheduler.status()


scheduler_runtime = SchedulerRuntime()


def scheduler_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return SchedulerSettings.from_environ(env).enabled
