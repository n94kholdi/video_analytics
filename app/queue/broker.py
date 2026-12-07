"""Broker contract shared by every backend.

The contract is deliberately small: enqueue, dequeue, ack, nack, inspect.
Priority selection across queues belongs to the dispatcher, not to a model
client. Retry and DLQ are queue policy, not consumer policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence

from app.contracts.schemas import QueueEnvelope, QueueName
from app.queue.metrics import QueueSnapshot
from app.queue.specs import QueueSpec


@dataclass(frozen=True, slots=True)
class EnqueuedItem:
    """A message plus its immutable routing and expiry facts."""

    envelope: QueueEnvelope
    expires_at: float
    receipt: str | None = None

    @property
    def queue(self) -> QueueName:
        return self.envelope.queue


@dataclass(frozen=True, slots=True)
class EnqueueResult:
    """Outcome of admission. Rejection is never silent."""

    accepted: bool
    reason: str | None = None
    evicted: int = 0


@dataclass(frozen=True, slots=True)
class DlqEntry:
    """Dead-letter record with the failure reason and attempt count."""

    envelope: QueueEnvelope
    reason: str
    attempts: int
    failed_at_utc: datetime


class QueueBroker(Protocol):
    """Bounded queue abstraction. Implementations must not buffer without a cap."""

    def spec(self, queue: QueueName) -> QueueSpec: ...

    def enqueue(self, envelope: QueueEnvelope) -> EnqueueResult: ...

    def dequeue(
        self,
        queues: Sequence[QueueName] | None = None,
        timeout: float = 0.0,
    ) -> EnqueuedItem | None: ...

    def ack(self, item: EnqueuedItem) -> None: ...

    def nack(self, item: EnqueuedItem, reason: str = "consumer_error") -> None: ...

    def depth(self, queue: QueueName) -> int: ...

    def snapshot(self, queue: QueueName) -> QueueSnapshot: ...

    def dlq_entries(self, queue: QueueName) -> tuple[DlqEntry, ...]: ...

    def close(self) -> None: ...
