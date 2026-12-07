"""Bounded-label scheduler metrics.

Every claim, skip, expiry, reclaim, park, and rejection is counted with a
reason, so admission control is observable instead of silent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Mapping

_COUNTERS = (
    "due_total",
    "claimed_total",
    "started_total",
    "completed_total",
    "failed_total",
    "late_total",
    "expired_total",
    "skipped_total",
    "reclaimed_total",
    "lease_lost_total",
    "timed_out_total",
    "parked_total",
    "rejected_total",
)


@dataclass(frozen=True)
class SchedulerSnapshot:
    """Point-in-time scheduler state for tests, scripts, and ``/metrics``."""

    owner: str
    inflight: int
    max_in_flight: int
    ready_depth: int
    due_total: int = 0
    claimed_total: int = 0
    started_total: int = 0
    completed_total: int = 0
    failed_total: int = 0
    late_total: int = 0
    expired_total: int = 0
    skipped_total: int = 0
    reclaimed_total: int = 0
    lease_lost_total: int = 0
    timed_out_total: int = 0
    parked_total: int = 0
    rejected_total: Mapping[str, int] = field(default_factory=dict)

    @property
    def rejected_sum(self) -> int:
        return sum(self.rejected_total.values())


class SchedulerMetrics:
    """Thread-safe counters. Labels are limited to a fixed reason set."""

    def __init__(self, owner: str = "") -> None:
        self.owner = owner
        self._lock = threading.Lock()
        self._counters = {name: 0 for name in _COUNTERS}
        self._rejected: dict[str, int] = {}
        self._inflight = 0
        self._max_in_flight = 0
        self._ready_depth = 0

    def increment(self, counter: str, amount: int = 1) -> None:
        if counter not in _COUNTERS:
            raise KeyError(f"unknown scheduler counter {counter!r}")
        if counter == "rejected_total":
            raise KeyError("use reject(reason)")
        with self._lock:
            self._counters[counter] += amount

    def reject(self, reason: str, amount: int = 1) -> None:
        with self._lock:
            self._rejected[reason] = self._rejected.get(reason, 0) + amount

    def set_capacity(self, *, inflight: int, max_in_flight: int, ready_depth: int) -> None:
        with self._lock:
            self._inflight = max(0, int(inflight))
            self._max_in_flight = max(0, int(max_in_flight))
            self._ready_depth = max(0, int(ready_depth))

    def snapshot(self) -> SchedulerSnapshot:
        with self._lock:
            counters = dict(self._counters)
            rejected = dict(self._rejected)
            inflight = self._inflight
            max_in_flight = self._max_in_flight
            ready_depth = self._ready_depth
        return SchedulerSnapshot(
            owner=self.owner,
            inflight=inflight,
            max_in_flight=max_in_flight,
            ready_depth=ready_depth,
            rejected_total=rejected,
            **{name: value for name, value in counters.items() if name != "rejected_total"},
        )

    def render_prometheus(self) -> str:
        snapshot = self.snapshot()
        lines: list[str] = []
        gauges = (
            ("video_scheduler_inflight", "Jobs currently holding a lease.", snapshot.inflight),
            (
                "video_scheduler_max_inflight",
                "Configured max in-flight limit.",
                snapshot.max_in_flight,
            ),
            ("video_scheduler_ready_depth", "Jobs due and unclaimed.", snapshot.ready_depth),
        )
        for name, help_text, value in gauges:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value}")
        counters = (
            ("video_scheduler_due_total", "Jobs found due.", snapshot.due_total),
            ("video_scheduler_claimed_total", "Leases granted.", snapshot.claimed_total),
            ("video_scheduler_started_total", "Executor runs started.", snapshot.started_total),
            ("video_scheduler_completed_total", "Jobs finished successfully.", snapshot.completed_total),
            ("video_scheduler_failed_total", "Jobs finished with an error.", snapshot.failed_total),
            ("video_scheduler_late_total", "Jobs that started after their due time.", snapshot.late_total),
            ("video_scheduler_expired_total", "Jobs skipped because the deadline passed.", snapshot.expired_total),
            ("video_scheduler_skipped_total", "Jobs lost to a competing claim.", snapshot.skipped_total),
            ("video_scheduler_reclaimed_total", "Leases recovered after owner death.", snapshot.reclaimed_total),
            ("video_scheduler_lease_lost_total", "Heartbeats that found the lease gone.", snapshot.lease_lost_total),
            ("video_scheduler_timed_out_total", "Leases stopped being renewed after the job timeout.", snapshot.timed_out_total),
            ("video_scheduler_parked_total", "Jobs parked after too many attempts.", snapshot.parked_total),
        )
        for name, help_text, value in counters:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name} {int(value)}")
        lines.append("# HELP video_scheduler_rejected_total Jobs refused, by reason.")
        lines.append("# TYPE video_scheduler_rejected_total counter")
        for reason in sorted(snapshot.rejected_total):
            lines.append(
                f'video_scheduler_rejected_total{{reason="{_escape(reason)}"}} '
                f"{int(snapshot.rejected_total[reason])}"
            )
        return "\n".join(lines) + "\n"


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


DEFAULT_SCHEDULER_METRICS = SchedulerMetrics()
