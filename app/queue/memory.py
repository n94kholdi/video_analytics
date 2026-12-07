"""In-memory bounded broker used by tests and local load checks.

This is the reference implementation of the queue policy: it is deterministic,
supports an injected clock, and enforces the same contract that the production
broker adapter must enforce. It is not a production transport.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Callable, Mapping, Sequence

from app.contracts.schemas import QueueEnvelope, QueueName
from app.queue.broker import DlqEntry, EnqueuedItem, EnqueueResult
from app.queue.metrics import DEFAULT_REGISTRY, QueueMetrics, QueueMetricsRegistry, QueueSnapshot
from app.queue.specs import QueueSpec, default_specs


_BOUNDED_REASONS = frozenset(
    {
        "consumer_error",
        "timeout",
        "rejected",
        "queue_full",
        "retry_queue_full",
        "retry_evict",
        "dlq_full",
        "other",
    }
)


def _bounded_reason(reason: str) -> str:
    return reason if reason in _BOUNDED_REASONS else "other"


@dataclass
class _QueueState:
    spec: QueueSpec
    metrics: QueueMetrics
    items: deque[EnqueuedItem] = field(default_factory=deque)
    dlq: deque[DlqEntry] = field(default_factory=deque)
    dedupe: set[str] = field(default_factory=set)


class InMemoryBroker:
    """Bounded, priority-aware broker. Every count is capped."""

    def __init__(
        self,
        specs: Mapping[QueueName, QueueSpec] | None = None,
        *,
        registry: QueueMetricsRegistry | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self._registry = registry if registry is not None else DEFAULT_REGISTRY
        self._lock = threading.RLock()
        self._not_empty = threading.Condition(self._lock)
        self._closed = False
        table = dict(default_specs() if specs is None else specs)
        missing = set(self._all_names()) - set(table)
        if missing:
            raise ValueError(f"missing queue specs: {sorted(missing)}")
        self._states: dict[QueueName, _QueueState] = {
            name: _QueueState(spec=table[name], metrics=self._registry.for_queue(name, table[name]))
            for name in self._all_names()
        }

    @staticmethod
    def _all_names() -> tuple[QueueName, ...]:
        return ("q.rt.light", "q.sam.fruit", "q.vlm.incident", "q.vlm.fruit", "q.postprocess")

    @property
    def registry(self) -> QueueMetricsRegistry:
        return self._registry

    def spec(self, queue: QueueName) -> QueueSpec:
        return self._state(queue).spec

    def enqueue(self, envelope: QueueEnvelope) -> EnqueueResult:
        state = self._state(envelope.queue)
        spec = state.spec
        if envelope.meta.priority != spec.priority:
            raise ValueError(
                f"queue_priority_mismatch: {envelope.queue} requires {spec.priority}"
            )
        if envelope.drop_policy != spec.drop_policy:
            raise ValueError(
                f"queue_drop_policy_mismatch: {envelope.queue} requires {spec.drop_policy}"
            )
        if envelope.max_attempts != spec.max_attempts:
            raise ValueError(
                f"queue_max_attempts_mismatch: {envelope.queue} requires {spec.max_attempts}"
            )
        now = self._clock()
        expires_at = _expires_at(envelope, spec)
        if expires_at <= now:
            with self._lock:
                state.metrics.increment("expired_total")
                self._refresh(state, now)
            return EnqueueResult(accepted=False, reason="expired")

        dedupe_key = envelope.dedupe_key if spec.dedupe_keyed else None
        with self._lock:
            if dedupe_key is not None and dedupe_key in state.dedupe:
                state.metrics.increment("deduped_total")
                self._refresh(state, now)
                return EnqueueResult(accepted=False, reason="duplicate")

            self._purge_expired(state, now)
            evicted = 0
            if len(state.items) >= spec.max_depth:
                if spec.drop_policy == "oldest":
                    self._evict_oldest(state, now, reason="queue_full_oldest")
                    evicted = 1
                elif spec.drop_policy == "expired":
                    state.metrics.dropped("queue_full_reject")
                    self._refresh(state, now)
                    return EnqueueResult(accepted=False, reason="queue_full")
                else:
                    victim = state.items.popleft()
                    self._forget_dedupe(state, victim)
                    self._to_dlq(state, victim, "queue_full", now)
                    state.metrics.dropped("queue_full")
                    evicted = 1

            state.items.append(EnqueuedItem(envelope=envelope, expires_at=expires_at))
            if dedupe_key is not None:
                state.dedupe.add(dedupe_key)
            state.metrics.increment("enqueued_total")
            self._refresh(state, now)
            self._not_empty.notify()
            return EnqueueResult(accepted=True, evicted=evicted)

    def dequeue(
        self,
        queues: Sequence[QueueName] | None = None,
        timeout: float = 0.0,
    ) -> EnqueuedItem | None:
        names = tuple(self._state(queue).spec.name for queue in (queues or self._all_names()))
        deadline = time.monotonic() + max(0.0, timeout)
        with self._not_empty:
            while not self._closed:
                now = self._clock()
                best: tuple[tuple[float, float, int, str], _QueueState, EnqueuedItem] | None = None
                for name in names:
                    state = self._states[name]
                    self._purge_expired(state, now)
                    if not state.items:
                        continue
                    head = state.items[0]
                    age_ms = _age_ms(head, now)
                    key = (
                        _effective_priority(state.spec, age_ms),
                        head.envelope.enqueued_at_utc.timestamp(),
                        state.spec.priority,
                        name,
                    )
                    if best is None or key < best[0]:
                        best = (key, state, head)
                if best is not None:
                    _, state, item = best
                    state.items.popleft()
                    self._forget_dedupe(state, item)
                    state.metrics.increment("consumed_total")
                    self._refresh(state, now)
                    return item
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._not_empty.wait(min(remaining, 0.05))
        return None

    def ack(self, item: EnqueuedItem) -> None:
        """At-least-once: acknowledgement releases broker bookkeeping only."""

        self._state(item.queue)

    def nack(self, item: EnqueuedItem, reason: str = "consumer_error") -> None:
        state = self._state(item.queue)
        spec = state.spec
        now = self._clock()
        with self._lock:
            if item.expires_at <= now:
                state.metrics.increment("expired_total")
                self._refresh(state, now)
                return
            if spec.max_attempts == 0:
                state.metrics.dropped(f"nack_{_bounded_reason(reason)}")
                self._refresh(state, now)
                return
            if item.envelope.attempt < spec.max_attempts:
                state.metrics.increment("retried_total")
                retried = EnqueuedItem(
                    envelope=item.envelope.model_copy(
                        update={"attempt": item.envelope.attempt + 1}
                    ),
                    expires_at=item.expires_at,
                )
                self._purge_expired(state, now)
                if len(state.items) >= spec.max_depth:
                    if spec.drop_policy == "oldest":
                        self._evict_oldest(state, now, reason="retry_evict")
                    else:
                        self._to_dlq(state, retried, "retry_queue_full", now)
                        self._refresh(state, now)
                        return
                state.items.append(retried)
                self._refresh(state, now)
                self._not_empty.notify()
                return
            self._to_dlq(state, item, reason, now)
            self._refresh(state, now)

    def depth(self, queue: QueueName) -> int:
        with self._lock:
            return len(self._state(queue).items)

    def snapshot(self, queue: QueueName) -> QueueSnapshot:
        now = self._clock()
        with self._lock:
            state = self._state(queue)
            self._purge_expired(state, now)
            self._refresh(state, now)
            return state.metrics.snapshot()

    def dlq_entries(self, queue: QueueName) -> tuple[DlqEntry, ...]:
        with self._lock:
            return tuple(self._state(queue).dlq)

    def close(self) -> None:
        with self._not_empty:
            self._closed = True
            for state in self._states.values():
                state.items.clear()
                state.dedupe.clear()
            self._not_empty.notify_all()

    def _state(self, queue: QueueName) -> _QueueState:
        try:
            return self._states[queue]
        except KeyError as exc:
            raise KeyError(f"unknown queue {queue!r}") from exc

    def _purge_expired(self, state: _QueueState, now: float) -> int:
        if not any(item.expires_at <= now for item in state.items):
            return 0
        # Transient rebuild; its size is bounded by spec.max_depth.
        kept: deque[EnqueuedItem] = deque()
        expired = 0
        for item in state.items:
            if item.expires_at <= now:
                expired += 1
                self._forget_dedupe(state, item)
            else:
                kept.append(item)
        state.items = kept
        if expired:
            state.metrics.increment("expired_total", expired)
            self._refresh(state, now)
        return expired

    def _evict_oldest(self, state: _QueueState, now: float, *, reason: str) -> None:
        victim = state.items.popleft()
        self._forget_dedupe(state, victim)
        state.metrics.dropped(reason)
        self._refresh(state, now)

    def _to_dlq(self, state: _QueueState, item: EnqueuedItem, reason: str, now: float) -> None:
        reason = _bounded_reason(reason)
        if len(state.dlq) >= state.spec.dlq_max_depth:
            state.dlq.popleft()
            state.metrics.dropped("dlq_full")
        state.dlq.append(
            DlqEntry(
                envelope=item.envelope,
                reason=reason,
                attempts=item.envelope.attempt + 1,
                failed_at_utc=datetime.fromtimestamp(now, timezone.utc),
            )
        )
        state.metrics.moved_to_dlq(reason)

    @staticmethod
    def _forget_dedupe(state: _QueueState, item: EnqueuedItem) -> None:
        key = item.envelope.dedupe_key
        if key is not None:
            state.dedupe.discard(key)

    def _refresh(self, state: _QueueState, now: float) -> None:
        oldest_ms = _age_ms(state.items[0], now) if state.items else 0.0
        state.metrics.set_gauges(
            depth=len(state.items),
            oldest_age_ms=oldest_ms,
            dlq_depth=len(state.dlq),
        )


def _expires_at(envelope: QueueEnvelope, spec: QueueSpec) -> float:
    ttl_ms = min(envelope.meta.ttl_ms, spec.ttl_ms)
    return envelope.enqueued_at_utc.timestamp() + ttl_ms / 1000.0


def _age_ms(item: EnqueuedItem, now: float) -> float:
    return max(0.0, (now - item.envelope.enqueued_at_utc.timestamp()) * 1000.0)


def _effective_priority(spec: QueueSpec, age_ms: float) -> float:
    """Aging keeps a low-priority queue from starving forever."""

    if spec.aging_after_ms <= 0 or age_ms <= spec.aging_after_ms:
        return float(spec.priority)
    boost = int((age_ms - spec.aging_after_ms) // spec.aging_interval_ms)
    return float(max(0, spec.priority - boost))
