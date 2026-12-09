"""Inference service: gates, dispatchers, deadlines, and residency (S6).

One process owns one process role. Jobs enter through a bounded ``ModelGate``
that enforces priority, reserved incident capacity, queue depth, TTL, and
``batch_size``. Execution goes to an ``JobExecutor``: an in-process adapter or a
pinned child process.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
import threading
import time
from typing import Any, Mapping, Protocol
from uuid import uuid4

from app.inference.admission import AdmissionRejected, GateSet, Ticket
from app.inference.config import InferenceConfig
from app.inference.residency import VramTrace


class InferenceError(RuntimeError):
    """Base error for a failed inference job."""

class InferenceUnavailable(InferenceError):
    """No resident model can serve the request now."""


class InferenceTimeout(InferenceError):
    """The job did not complete before its deadline."""


def _percentile(samples: list[float], fraction: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return round(float(ordered[index]), 2)


class JobExecutor(Protocol):
    """Runs one job on a model that is resident unless release is sequential."""

    def execute(self, task: str, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def ready(self, task: str) -> bool: ...

    def status(self) -> Mapping[str, Any]: ...

    def stop(self) -> None: ...


@dataclass(slots=True)
class JobResult:
    task: str
    op: str
    data: Mapping[str, Any]
    queue_ms: float
    run_ms: float


class InferenceService:
    """Bounded, priority-aware front for resident models."""

    def __init__(
        self,
        config: InferenceConfig,
        executor: JobExecutor,
        *,
        clock: Any = time.monotonic,
        vram: VramTrace | None = None,
        vram_sample_every: int = 25,
    ) -> None:
        self.config = config
        self.executor = executor
        self._clock = clock
        self.gates = GateSet(dict(config.models), clock=clock)
        self.vram = vram or (VramTrace() if config.sample_vram else None)
        self._vram_sample_every = max(1, vram_sample_every)
        self._pools: dict[str, ThreadPoolExecutor] = {}
        self._dispatchers: dict[str, threading.Thread] = {}
        self._futures: dict[str, Future] = {}
        self._tickets: dict[str, Ticket] = {}
        self._task_waits: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._stopping = threading.Event()
        self.completed = 0
        self.failed = 0

    # -- lifecycle ----------------------------------------------------
    def start(self) -> None:
        if self._started_at is not None:
            return
        self._started_at = self._clock()
        for key in self.gates.keys():
            pool = ThreadPoolExecutor(
                max_workers=self._family_capacity(key),
                thread_name_prefix=f"infer-{key}",
            )
            self._pools[key] = pool
            thread = threading.Thread(
                target=self._dispatch_loop,
                args=(key,),
                name=f"dispatch-{key}",
                daemon=True,
            )
            self._dispatchers[key] = thread
            thread.start()

    def _family_capacity(self, key: str) -> int:
        return max(
            model.max_concurrency
            for model in self.config.models.values()
            if model.model_key == key
        )

    def stop(self, *, reason: str = "shutdown") -> None:
        self._stopping.set()
        self.gates.close()
        for thread in self._dispatchers.values():
            thread.join(timeout=2.0)
        for pool in self._pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        self._pools.clear()
        self.executor.stop()
        self._started_at = None

    @property
    def started(self) -> bool:
        return self._started_at is not None

    def ready(self) -> bool:
        if not self.started:
            return False
        alive = all(thread.is_alive() for thread in self._dispatchers.values())
        if self.config.unload_after_job:
            # Sequential release keeps models cold between jobs; readiness is
            # about the service being able to accept and load a job.
            return alive
        return alive and all(self.executor.ready(task) for task in self.config.models)

    # -- jobs ---------------------------------------------------------
    def submit(
        self,
        task: str,
        op: str,
        payload: Mapping[str, Any] | None = None,
        *,
        deadline_ms: int | None = None,
        timeout_s: float | None = None,
    ) -> JobResult:
        """Block until the job finishes or its deadline passes."""

        model = self.config.model(task)
        gate = self.gates.gate(task)
        now = self._clock()
        budget = model.deadline_ms if deadline_ms is None else min(deadline_ms, model.deadline_ms)
        ticket = Ticket(
            ticket_id=uuid4().hex,
            task=task,
            priority=model.priority,
            enqueued_at=now,
            deadline_at=now + budget / 1000.0,
            payload={"op": op, "payload": dict(payload or {})},
            reserved_slots=model.reserved_slots,
        )
        future: Future = Future()
        with self._lock:
            self._futures[ticket.ticket_id] = future
            self._tickets[ticket.ticket_id] = ticket
        try:
            gate.submit(ticket)
        except AdmissionRejected as exc:
            with self._lock:
                self._futures.pop(ticket.ticket_id, None)
                self._tickets.pop(ticket.ticket_id, None)
            raise InferenceUnavailable(str(exc)) from exc

        wait = (timeout_s if timeout_s is not None else budget / 1000.0) + 0.05
        try:
            result = future.result(timeout=max(0.01, wait))
        except FutureTimeout as exc:
            ticket.attempts = -1
            with self._lock:
                self._futures.pop(ticket.ticket_id, None)
                self._tickets.pop(ticket.ticket_id, None)
            raise InferenceTimeout(
                f"{task}: no result within {round(wait, 3)}s; deadline {budget}ms"
            ) from exc
        finally:
            if not future.done():
                future.cancel()
        if isinstance(result, BaseException):
            raise result
        return result

    def status(self) -> dict[str, Any]:
        gates = self.gates.describe()
        vram = self.vram.verdict() if self.vram is not None else {"available": False}
        waits = {
            task: {
                "p50_ms": _percentile(samples, 0.50),
                "p95_ms": _percentile(samples, 0.95),
                "p99_ms": _percentile(samples, 0.99),
                "samples": len(samples),
            }
            for task, samples in self._task_waits.items()
        }
        return {
            "profile": self.config.profile,
            "role": self.config.role,
            "started": self.started,
            "ready": self.ready(),
            "completed": self.completed,
            "failed": self.failed,
            "unload_after_job": self.config.unload_after_job,
            "gpu_map": {
                task: list(model.gpus) for task, model in self.config.models.items()
            },
            "gates": gates,
            "task_waits": waits,
            "executor": dict(self.executor.status()),
            "vram": vram,
            "incident_p95_ms": waits.get("vlm_incident", {}).get("p95_ms"),
        }

    def render_prometheus(self) -> str:
        text = self.gates.render_prometheus()
        text += "# TYPE inference_completed_total counter\n"
        text += f"inference_completed_total {self.completed}\n"
        text += "# TYPE inference_failed_total counter\n"
        text += f"inference_failed_total {self.failed}\n"
        if self.vram is not None and self.vram.samples:
            last = self.vram.samples[-1]
            text += "# TYPE inference_vram_used_mb gauge\n"
            text += f'inference_vram_used_mb{{gpu="{last.gpu}"}} {last.used_mb}\n'
        return text

    # -- dispatch -----------------------------------------------------
    def _dispatch_loop(self, key: str) -> None:
        gate = self.gates.gate_by_key(key)
        pool = self._pools[key]
        while not self._stopping.is_set():
            batch = gate.next_batch(timeout=0.25)
            for ticket in batch:
                pool.submit(self._run_ticket, ticket)
            if not batch:
                continue

    def _run_ticket(self, ticket: Ticket) -> None:
        gate = self.gates.gate(ticket.task)
        started = self._clock()
        queue_ms = round((started - ticket.enqueued_at) * 1000, 2)
        waits = self._task_waits.setdefault(ticket.task, [])
        waits.append(queue_ms)
        if len(waits) > 4096:
            del waits[: len(waits) - 4096]
        with self._lock:
            future = self._futures.get(ticket.ticket_id)
            cancelled = future is None or future.cancelled()
        if cancelled:
            gate.complete(1)
            return
        envelope = ticket.payload or {}
        try:
            if self._clock() >= ticket.deadline_at:
                raise InferenceTimeout(f"{ticket.task}: deadline passed in queue")
            data = self.executor.execute(
                ticket.task, str(envelope.get("op")), dict(envelope.get("payload") or {})
            )
        except BaseException as exc:  # noqa: BLE001 - must reach the caller
            self.failed += 1
            with self._lock:
                current = self._futures.pop(ticket.ticket_id, None)
                self._tickets.pop(ticket.ticket_id, None)
            if current is not None and not current.done():
                current.set_result(exc)  # type: ignore[arg-type]
            gate.complete(1)
            self._maybe_sample_vram()
            return
        self.completed += 1
        run_ms = round((self._clock() - started) * 1000, 2)
        with self._lock:
            current = self._futures.pop(ticket.ticket_id, None)
            self._tickets.pop(ticket.ticket_id, None)
        if current is not None and not current.done():
            current.set_result(JobResult(ticket.task, str(envelope.get("op")), data, queue_ms, run_ms))
        gate.complete(1)
        self._maybe_sample_vram()

    def _maybe_sample_vram(self) -> None:
        if self.vram is None:
            return
        if (self.completed + self.failed) % self._vram_sample_every == 0:
            self.vram.observe()
