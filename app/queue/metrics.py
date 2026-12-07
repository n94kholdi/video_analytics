"""Bounded-label queue metrics.

Metric names follow PLANNING section 10. Labels are limited to the queue name
and a fixed drop/DLQ reason set, so cardinality cannot grow with traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Mapping

_COUNTERS = (
    "enqueued_total",
    "consumed_total",
    "expired_total",
    "retried_total",
    "deduped_total",
)


@dataclass(frozen=True)
class QueueSnapshot:
    """Point-in-time state consumed by tests, scripts and the /metrics endpoint."""

    queue: str
    depth: int
    max_depth: int
    ttl_ms: int
    priority: int
    oldest_age_ms: float
    enqueued_total: int = 0
    consumed_total: int = 0
    expired_total: int = 0
    retried_total: int = 0
    deduped_total: int = 0
    dropped_total: Mapping[str, int] = field(default_factory=dict)
    dlq_total: Mapping[str, int] = field(default_factory=dict)
    dlq_depth: int = 0

    @property
    def dropped_sum(self) -> int:
        return sum(self.dropped_total.values())


class QueueMetrics:
    """Thread-safe counters and gauges for one queue."""

    def __init__(self, queue: str) -> None:
        self.queue = queue
        self._lock = threading.Lock()
        self._counters = {name: 0 for name in _COUNTERS}
        self._dropped: dict[str, int] = {}
        self._dlq: dict[str, int] = {}
        self._depth = 0
        self._oldest_age_ms = 0.0
        self._dlq_depth = 0
        self._max_depth = 0
        self._ttl_ms = 0
        self._priority = 0

    def configure(self, *, max_depth: int, ttl_ms: int, priority: int) -> None:
        with self._lock:
            self._max_depth = max_depth
            self._ttl_ms = ttl_ms
            self._priority = priority

    def increment(self, counter: str, amount: int = 1) -> None:
        if counter not in _COUNTERS:
            raise KeyError(f"unknown counter {counter!r}")
        with self._lock:
            self._counters[counter] += amount

    def dropped(self, reason: str, amount: int = 1) -> None:
        with self._lock:
            self._dropped[reason] = self._dropped.get(reason, 0) + amount

    def moved_to_dlq(self, reason: str, amount: int = 1) -> None:
        with self._lock:
            self._dlq[reason] = self._dlq.get(reason, 0) + amount

    def set_gauges(self, *, depth: int, oldest_age_ms: float, dlq_depth: int = 0) -> None:
        with self._lock:
            self._depth = depth
            self._oldest_age_ms = max(0.0, float(oldest_age_ms))
            self._dlq_depth = dlq_depth

    def snapshot(self) -> QueueSnapshot:
        with self._lock:
            return QueueSnapshot(
                queue=self.queue,
                depth=self._depth,
                max_depth=self._max_depth,
                ttl_ms=self._ttl_ms,
                priority=self._priority,
                oldest_age_ms=self._oldest_age_ms,
                dropped_total=dict(self._dropped),
                dlq_total=dict(self._dlq),
                dlq_depth=self._dlq_depth,
                **self._counters,
            )


class QueueMetricsRegistry:
    """Registry shared by the broker and the scrape endpoint."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: dict[str, QueueMetrics] = {}

    def for_queue(self, queue: str, spec: object | None = None) -> QueueMetrics:
        with self._lock:
            metrics = self._queues.get(queue)
            if metrics is None:
                metrics = QueueMetrics(queue)
                self._queues[queue] = metrics
        if spec is not None:
            metrics.configure(
                max_depth=int(getattr(spec, "max_depth")),
                ttl_ms=int(getattr(spec, "ttl_ms")),
                priority=int(getattr(spec, "priority")),
            )
        return metrics

    def snapshots(self) -> list[QueueSnapshot]:
        with self._lock:
            metrics = list(self._queues.values())
        return [item.snapshot() for item in sorted(metrics, key=lambda item: item.queue)]

    def render_prometheus(self) -> str:
        """Prometheus text exposition. No queue history means HELP/TYPE only."""

        lines: list[str] = []
        snapshots = self.snapshots()
        gauges = (
            ("video_queue_depth", "Current bounded queue depth.", "depth"),
            ("video_queue_max_depth", "Configured queue depth limit.", "max_depth"),
            ("video_queue_ttl_ms", "Configured queue TTL in milliseconds.", "ttl_ms"),
            ("video_queue_priority", "Configured queue priority; lower runs first.", "priority"),
            ("video_queue_oldest_age_ms", "Age of the oldest queued message.", "oldest_age_ms"),
            ("video_queue_dlq_depth", "Current dead-letter queue depth.", "dlq_depth"),
        )
        counters = (
            ("video_queue_enqueued_total", "Messages accepted by the queue.", "enqueued_total"),
            ("video_queue_consumed_total", "Messages delivered to a consumer.", "consumed_total"),
            ("video_queue_expired_total", "Messages dropped because TTL passed.", "expired_total"),
            ("video_queue_retried_total", "Bounded retries scheduled.", "retried_total"),
            ("video_queue_deduped_total", "Duplicate keys rejected.", "deduped_total"),
        )
        for name, help_text, _ in gauges:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
        for name, help_text, _ in counters:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} counter")
        lines.append("# HELP video_queue_dropped_total Messages dropped, by reason.")
        lines.append("# TYPE video_queue_dropped_total counter")
        lines.append("# HELP video_queue_dlq_total Messages moved to DLQ, by reason.")
        lines.append("# TYPE video_queue_dlq_total counter")
        for snapshot in snapshots:
            label = _label(snapshot.queue)
            for name, _, attr in gauges:
                lines.append(f"{name}{label} {_number(getattr(snapshot, attr))}")
            for name, _, attr in counters:
                lines.append(f"{name}{label} {int(getattr(snapshot, attr))}")
            for reason in sorted(snapshot.dropped_total):
                lines.append(
                    f'video_queue_dropped_total{{queue="{_escape(snapshot.queue)}",'
                    f'reason="{_escape(reason)}"}} {snapshot.dropped_total[reason]}'
                )
            for reason in sorted(snapshot.dlq_total):
                lines.append(
                    f'video_queue_dlq_total{{queue="{_escape(snapshot.queue)}",'
                    f'reason="{_escape(reason)}"}} {snapshot.dlq_total[reason]}'
                )
        return "\n".join(lines) + "\n"


def _label(queue: str) -> str:
    return f'{{queue="{_escape(queue)}"}}'


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.3f}"


DEFAULT_REGISTRY = QueueMetricsRegistry()
