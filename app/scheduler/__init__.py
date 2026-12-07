"""Central scheduler module (S3).

Public surface:
- ``cadence``: deterministic phase and jitter; ``spread_burst`` for due herds.
- ``InMemoryLeaseStore`` / ``SqlLeaseStore``: atomic claim and durable leases.
- ``Scheduler``: due detection, admission control, heartbeat, dispatch.
- ``scheduler_runtime``: feature-flagged service holder.
- ``scheduler_metrics``: bounded-label counters rendered by ``/metrics``.

The scheduler is off unless ``VIDEO_ANALYTICS_SCHEDULER_ENABLED=true``.
"""

from app.scheduler.cadence import (
    JitterPolicy,
    due_after_miss,
    next_due,
    phase_seconds,
    spread_burst,
)
from app.scheduler.lease import CapacityExceeded, Job, Lease, LeaseLost, LeaseStore
from app.scheduler.metrics import (
    DEFAULT_SCHEDULER_METRICS,
    SchedulerMetrics,
    SchedulerSnapshot,
)
from app.scheduler.runtime import (
    SchedulerRuntime,
    build_scheduler,
    build_store,
    scheduler_enabled,
    scheduler_runtime,
)
from app.scheduler.service import JobHandler, Scheduler, TickReport
from app.scheduler.settings import SchedulerSettings
from app.scheduler.store import InMemoryLeaseStore, SqlLeaseStore

scheduler_metrics = DEFAULT_SCHEDULER_METRICS

__all__ = [
    "CapacityExceeded",
    "DEFAULT_SCHEDULER_METRICS",
    "InMemoryLeaseStore",
    "JitterPolicy",
    "Job",
    "JobHandler",
    "Lease",
    "LeaseLost",
    "LeaseStore",
    "Scheduler",
    "SchedulerMetrics",
    "SchedulerRuntime",
    "SchedulerSettings",
    "SchedulerSnapshot",
    "SqlLeaseStore",
    "TickReport",
    "build_scheduler",
    "build_store",
    "due_after_miss",
    "next_due",
    "phase_seconds",
    "scheduler_enabled",
    "scheduler_metrics",
    "scheduler_runtime",
    "spread_burst",
]
