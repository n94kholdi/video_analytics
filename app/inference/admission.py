"""Bounded admission control per model (S6).

Every model has ``batch_size``, ``max_concurrency``, and a bounded wait queue.
The incident lane keeps reserved tokens so fruit work cannot fill the model.
Expired work is dropped with a counted reason; it is never processed late.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Literal

from app.inference.config import ModelRuntime

RejectReason = Literal["queue_full", "expired", "closed", "no_capacity"]


class AdmissionRejected(RuntimeError):
    """The model refused the job. ``reason`` is stable for metrics and retry."""

    def __init__(self, task: str, reason: RejectReason, detail: str = "") -> None:
        self.task = task
        self.reason = reason
        super().__init__(f"{task}: admission rejected ({reason}){': ' + detail if detail else ''}")


@dataclass(slots=True)
class Ticket:
    ticket_id: str
    task: str
    priority: int
    enqueued_at: float
    deadline_at: float
    payload: Any = None
    reserved_slots: int = 0
    attempts: int = 0

    def waited_seconds(self, now: float) -> float:
        return max(0.0, now - self.enqueued_at)

    def expired(self, now: float) -> bool:
        return now >= self.deadline_at


@dataclass(slots=True)
class GateStats:
    task: str
    admitted: int = 0
    rejected_queue_full: int = 0
    rejected_expired: int = 0
    rejected_closed: int = 0
    expired_in_queue: int = 0
    batches: int = 0
    max_batch_seen: int = 0
    peak_inflight: int = 0
    peak_depth: int = 0
    waits: list[float] = field(default_factory=list)

    def percentile(self, fraction: float) -> float | None:
        if not self.waits:
            return None
        ordered = sorted(self.waits)
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return round(ordered[index] * 1000.0, 2)


class ModelGate:
    """Priority-aware bounded gate for one resident model family."""

    def __init__(
        self,
        model_key: str,
        *,
        max_concurrency: int,
        max_queue_depth: int,
        batch_size: int,
        clock: Callable[[], float] = time.monotonic,
        aging_per_second: float = 0.5,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"{model_key}: max_concurrency must be >= 1")
        if max_queue_depth < 1:
            raise ValueError(f"{model_key}: max_queue_depth must be >= 1")
        if batch_size < 1:
            raise ValueError(f"{model_key}: batch_size must be >= 1")
        self.model_key = model_key
        self.max_concurrency = max_concurrency
        self.max_queue_depth = max_queue_depth
        self.batch_size = batch_size
        self._clock = clock
        self._aging = aging_per_second
        self._condition = threading.Condition()
        self._pending: list[Ticket] = []
        self._inflight = 0
        self._closed = False
        self._stats = GateStats(task=model_key)

    # -- intake -------------------------------------------------------
    def submit(self, ticket: Ticket) -> None:
        with self._condition:
            if self._closed:
                self._stats.rejected_closed += 1
                raise AdmissionRejected(self.model_key, "closed")
            if ticket.expired(self._clock()):
                self._stats.rejected_expired += 1
                raise AdmissionRejected(self.model_key, "expired", "deadline passed at intake")
            if len(self._pending) >= self.max_queue_depth:
                self._stats.rejected_queue_full += 1
                raise AdmissionRejected(
                    self.model_key,
                    "queue_full",
                    f"depth {len(self._pending)}/{self.max_queue_depth}",
                )
            self._pending.append(ticket)
            self._stats.peak_depth = max(self._stats.peak_depth, len(self._pending))
            self._condition.notify()

    # -- dispatch -----------------------------------------------------
    def next_batch(self, timeout: float = 0.5) -> list[Ticket]:
        """Block until a batch can start. Returns ``[]`` when the gate closes."""

        with self._condition:
            deadline = self._clock() + max(0.0, timeout)
            while True:
                if self._closed:
                    return []
                now = self._clock()
                self._purge_expired(now)
                batch = self._select_batch(now)
                if batch:
                    self._inflight += len(batch)
                    for ticket in batch:
                        self._stats.admitted += 1
                        self._stats.waits.append(ticket.waited_seconds(now))
                    if len(self._stats.waits) > 4096:
                        del self._stats.waits[: len(self._stats.waits) - 4096]
                    self._stats.batches += 1
                    self._stats.max_batch_seen = max(self._stats.max_batch_seen, len(batch))
                    self._stats.peak_inflight = max(self._stats.peak_inflight, self._inflight)
                    return batch
                remaining = deadline - now
                if remaining <= 0:
                    return []
                self._condition.wait(min(0.05, remaining))

    def complete(self, count: int = 1) -> None:
        with self._condition:
            self._inflight = max(0, self._inflight - count)
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    # -- state --------------------------------------------------------
    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._pending)

    @property
    def inflight(self) -> int:
        with self._condition:
            return self._inflight

    def oldest_age_ms(self) -> float:
        with self._condition:
            if not self._pending:
                return 0.0
            now = self._clock()
            return round(max(now - ticket.enqueued_at for ticket in self._pending) * 1000, 1)

    def stats(self) -> dict[str, Any]:
        with self._condition:
            now = self._clock()
            return {
                "model": self.model_key,
                "batch_size": self.batch_size,
                "max_concurrency": self.max_concurrency,
                "max_queue_depth": self.max_queue_depth,
                "depth": len(self._pending),
                "oldest_age_ms": round(
                    max((now - ticket.enqueued_at for ticket in self._pending), default=0.0) * 1000,
                    1,
                ),
                "inflight": self._inflight,
                "admitted": self._stats.admitted,
                "batches": self._stats.batches,
                "max_batch_seen": self._stats.max_batch_seen,
                "peak_inflight": self._stats.peak_inflight,
                "peak_depth": self._stats.peak_depth,
                "rejected_queue_full": self._stats.rejected_queue_full,
                "rejected_expired": self._stats.rejected_expired,
                "rejected_closed": self._stats.rejected_closed,
                "expired_in_queue": self._stats.expired_in_queue,
                "wait_p50_ms": self._stats.percentile(0.50),
                "wait_p95_ms": self._stats.percentile(0.95),
                "wait_p99_ms": self._stats.percentile(0.99),
            }

    def render_prometheus(self) -> str:
        state = self.stats()
        model = state["model"]
        lines = [
            '# HELP inference_queue_depth Pending jobs per model.',
            '# TYPE inference_queue_depth gauge',
            f'inference_queue_depth{{model="{model}"}} {state["depth"]}',
            '# TYPE inference_inflight gauge',
            f'inference_inflight{{model="{model}"}} {state["inflight"]}',
            '# TYPE inference_admitted_total counter',
            f'inference_admitted_total{{model="{model}"}} {state["admitted"]}',
            '# TYPE inference_rejected_total counter',
            f'inference_rejected_total{{model="{model}",reason="queue_full"}} {state["rejected_queue_full"]}',
            f'inference_rejected_total{{model="{model}",reason="expired"}} {state["rejected_expired"]}',
            '# TYPE inference_expired_total counter',
            f'inference_expired_total{{model="{model}"}} {state["expired_in_queue"]}',
            '# TYPE inference_batch_size gauge',
            f'inference_batch_size{{model="{model}",stat="max"}} {state["max_batch_seen"]}',
            '# TYPE inference_wait_p95_ms gauge',
            f'inference_wait_p95_ms{{model="{model}"}} {state["wait_p95_ms"] or 0.0}',
        ]
        return "\n".join(lines) + "\n"

    # -- internals ----------------------------------------------------
    def _purge_expired(self, now: float) -> None:
        if not self._pending:
            return
        kept: list[Ticket] = []
        for ticket in self._pending:
            if ticket.expired(now):
                self._stats.expired_in_queue += 1
            else:
                kept.append(ticket)
        self._pending = kept

    def _select_batch(self, now: float) -> list[Ticket]:
        capacity = self.max_concurrency - self._inflight
        if capacity <= 0:
            return []
        waiting_priorities = [item.priority for item in self._pending]
        eligible: list[Ticket] = []
        for ticket in self._pending:
            reserve = ticket.reserved_slots
            if reserve:
                # Reserved capacity is only withheld while higher-priority work
                # is waiting. An idle reserved token is borrowed, never wasted.
                higher_waiting = any(priority < ticket.priority for priority in waiting_priorities)
                if not higher_waiting:
                    reserve = 0
            if self._inflight < self.max_concurrency - reserve:
                eligible.append(ticket)
        if not eligible:
            return []
        eligible.sort(key=lambda ticket: self._effective_priority(ticket, now))
        head = eligible[0]
        batch = [head]
        if self.batch_size > 1 and capacity > 1:
            for ticket in eligible[1:]:
                if len(batch) >= self.batch_size or len(batch) >= capacity:
                    break
                if ticket.task != head.task or ticket.reserved_slots != head.reserved_slots:
                    continue
                batch.append(ticket)
        self._pending = [ticket for ticket in self._pending if ticket not in batch]
        return batch

    def _effective_priority(self, ticket: Ticket, now: float) -> float:
        """Lower wins. Aging lifts starved low-priority work."""

        return ticket.priority - self._aging * ticket.waited_seconds(now)


class GateSet:
    """All model gates for one process role.

    Gates are per resident model, not per task, so ``vlm_incident`` and
    ``vlm_fruit`` compete in one bounded queue with lane reservations.
    """

    def __init__(self, models: dict[str, ModelRuntime], *, clock: Callable[[], float] | None = None):
        resolved_clock = clock or time.monotonic
        families: dict[str, list[ModelRuntime]] = {}
        for model in models.values():
            families.setdefault(model.model_key, []).append(model)
        self._gates: dict[str, ModelGate] = {}
        self._task_gate: dict[str, str] = {}
        for key, lanes in families.items():
            self._gates[key] = ModelGate(
                key,
                max_concurrency=max(lane.max_concurrency for lane in lanes),
                max_queue_depth=max(lane.max_queue_depth for lane in lanes),
                batch_size=max(lane.batch_size for lane in lanes),
                clock=resolved_clock,
            )
            for lane in lanes:
                self._task_gate[lane.task] = key

    def gate(self, task: str) -> ModelGate:
        try:
            return self._gates[self._task_gate[task]]
        except KeyError as exc:
            raise KeyError(f"no gate for task {task!r}") from exc

    def gate_by_key(self, key: str) -> ModelGate:
        try:
            return self._gates[key]
        except KeyError as exc:
            raise KeyError(f"no gate for model {key!r}") from exc

    def keys(self) -> tuple[str, ...]:
        return tuple(self._gates)

    def tasks(self) -> tuple[str, ...]:
        return tuple(self._task_gate)

    def describe(self) -> dict[str, Any]:
        return {key: gate.stats() for key, gate in self._gates.items()}

    def render_prometheus(self) -> str:
        return "".join(gate.render_prometheus() for gate in self._gates.values())

    def close(self) -> None:
        for gate in self._gates.values():
            gate.close()
