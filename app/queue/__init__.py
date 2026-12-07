"""Bounded queue module (S2).

Public surface:
- ``QueueSpec`` / ``default_specs``: max depth, TTL, drop, retry, DLQ policy.
- ``InMemoryBroker``: reference policy implementation for tests and local load.
- ``queue_metrics``: shared bounded-label registry rendered by ``/metrics``.
"""

from app.queue.broker import DlqEntry, EnqueuedItem, EnqueueResult, QueueBroker
from app.queue.memory import InMemoryBroker
from app.queue.metrics import (
    DEFAULT_REGISTRY,
    QueueMetrics,
    QueueMetricsRegistry,
    QueueSnapshot,
)
from app.queue.specs import QUEUE_NAMES, QueueSpec, default_specs, get_spec

queue_metrics = DEFAULT_REGISTRY

__all__ = [
    "DEFAULT_REGISTRY",
    "DlqEntry",
    "EnqueuedItem",
    "EnqueueResult",
    "InMemoryBroker",
    "QUEUE_NAMES",
    "QueueBroker",
    "QueueMetrics",
    "QueueMetricsRegistry",
    "QueueSnapshot",
    "QueueSpec",
    "default_specs",
    "get_spec",
    "queue_metrics",
]
