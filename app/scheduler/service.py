"""Central scheduler loop: due detection, admission, lease, dispatch.

Invariants enforced here:

- One claim per job. Admission never enqueues a second copy.
- ``max_in_flight`` is a hard ceiling. Excess due work is refused with a
  reason, not buffered.
- A late job past its deadline is skipped and advanced forward. It is never
  replayed as a burst.
- Leases heartbeat while running. A dead owner's lease is reclaimed and the
  job runs once more, so a crash loses no job.
- The loop runs in its own process, not in a web request or a Next.js tick.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
import time
from typing import Callable, Iterable, Mapping

from app.scheduler import cadence
from app.scheduler.lease import Job, Lease, LeaseLost, LeaseStore
from app.scheduler.metrics import SchedulerMetrics
from app.scheduler.settings import SchedulerSettings

JobHandler = Callable[[Job], None]
Clock = Callable[[], float]


def _unhandled(job: Job) -> None:
    """Fail loud: a scheduler without a handler must not mark work done."""

    raise RuntimeError(
        f"no job handler installed; refusing to run {job.job_id} ({job.pool})"
    )


class SchedulerNotRunning(RuntimeError):
    """``tick`` was called after ``stop`` or before ``start``."""


@dataclass(frozen=True, slots=True)
class TickReport:
    now: float
    reclaimed: tuple[str, ...] = ()
    claimed: tuple[str, ...] = ()
    expired: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    parked: tuple[str, ...] = ()
    rejected: Mapping[str, int] = field(default_factory=dict)
    inflight: int = 0

    @property
    def claims(self) -> int:
        return len(self.claimed)


class Scheduler:
    """Lease-based dispatcher. Safe to instantiate many replicas."""

    def __init__(
        self,
        store: LeaseStore,
        settings: SchedulerSettings,
        handler: JobHandler | None = None,
        *,
        clock: Clock = time.time,
        metrics: SchedulerMetrics | None = None,
        pool_caps: Mapping[str, int] | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.handler = handler or _unhandled
        self._clock = clock
        self.metrics = metrics or SchedulerMetrics(settings.owner_id)
        self.pool_caps = dict(pool_caps or {})
        self._executor = executor or ThreadPoolExecutor(
            max_workers=settings.max_in_flight, thread_name_prefix="scheduler-job"
        )
        self._owns_executor = executor is None
        self._inflight: dict[str, Lease] = {}
        self._inflight_pool: dict[str, str] = {}
        self._stalled: set[str] = set()
        self._lock = Lock()
        self._stop = Event()
        self._threads: list[Thread] = []
        self._started = False
        self.last_tick_at: float | None = None
        self.last_error: str | None = None

    # -- registration ------------------------------------------------------

    def register(
        self,
        job_id: str,
        pool: str,
        interval_seconds: float,
        *,
        payload: Mapping[str, object] | None = None,
        next_due_at: float | None = None,
        spread: bool = True,
    ) -> Job:
        """Add or update a job. Due time is phase+jitter based, not ``now+5s``."""

        now = self._clock()
        body = dict(payload or {})
        if "camera_id" not in body:
            body["camera_id"] = job_id
        due = next_due_at
        if due is None:
            due = now + (
                self._burst_offset(job_id, interval_seconds)
                if spread
                else cadence.phase_seconds(job_id, interval_seconds)
            )
        job = Job(
            job_id=job_id,
            pool=pool,
            interval_seconds=interval_seconds,
            next_due_at=due,
            payload=body,
        )
        self.store.upsert_job(job)
        return job

    def sync_jobs(self, jobs: Iterable[Job]) -> None:
        """Idempotent upsert of a whole fleet; never resets a live lease."""

        for job in jobs:
            self.store.upsert_job(job)

    def _burst_offset(self, job_id: str, interval_seconds: float) -> float:
        policy = cadence.JitterPolicy(
            window_seconds=self.settings.jitter_window_seconds,
            ratio=self.settings.jitter_ratio,
        )
        return policy.offset_seconds(job_id, interval_seconds)

    # -- loop --------------------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._stop.clear()
        self._started = True
        self._threads = [
            Thread(target=self._tick_loop, name="scheduler-tick", daemon=True),
            Thread(target=self._heartbeat_loop, name="scheduler-heartbeat", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._threads.clear()
        self._started = False
        with self._lock:
            leases = list(self._inflight.values())
            self._inflight.clear()
            self._inflight_pool.clear()
        now = self._clock()
        for lease in leases:
            self.store.release(
                lease,
                next_due_at=cadence.due_after_miss(lease.job.camera_id, lease.job.interval_seconds, now),
                now=now,
                outcome="released",
            )
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def _tick_loop(self) -> None:
        while not self._stop.wait(self.settings.tick_interval_seconds):
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - a tick must never kill the loop
                self.last_error = str(exc)

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.settings.heartbeat_seconds):
            try:
                self._heartbeat()
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                self.last_error = str(exc)

    def _heartbeat(self) -> None:
        now = self._clock()
        with self._lock:
            leases = dict(self._inflight)
        for token, lease in leases.items():
            if now - lease.claimed_at > self.settings.job_timeout_seconds:
                if token not in self._stalled:
                    self._stalled.add(token)
                    self.metrics.increment("timed_out_total")
                continue
            try:
                renewed = self.store.heartbeat(lease, now, self.settings.lease_seconds)
            except LeaseLost:
                self.metrics.increment("lease_lost_total")
                with self._lock:
                    self._inflight.pop(token, None)
                    self._inflight_pool.pop(token, None)
                continue
            with self._lock:
                self._inflight[token] = renewed

    # -- one scheduling pass ----------------------------------------------

    def tick(self, now: float | None = None) -> TickReport:
        moment = self._clock() if now is None else now
        reclaimed: list[str] = []
        claimed: list[str] = []
        expired: list[str] = []
        skipped: list[str] = []
        parked: list[str] = []
        rejected: dict[str, int] = {}

        for job in self.store.reclaim_expired(moment):
            reclaimed.append(job.job_id)
        if reclaimed:
            self.metrics.increment("reclaimed_total", len(reclaimed))

        with self._lock:
            inflight = len(self._inflight)
            pool_counts: dict[str, int] = {}
            for pool in self._inflight_pool.values():
                pool_counts[pool] = pool_counts.get(pool, 0) + 1

        capacity = self.settings.max_in_flight - inflight
        due = self.store.due_jobs(moment, limit=self.settings.max_claims_per_tick)
        if due:
            self.metrics.increment("due_total", len(due))

        for job in due:
            if capacity <= 0:
                rejected["in_flight"] = rejected.get("in_flight", 0) + 1
                continue
            lateness = moment - job.next_due_at
            deadline = max(0.001, job.interval_seconds * self.settings.max_lateness_ratio)
            if lateness > deadline:
                expired.append(job.job_id)
                self.metrics.increment("expired_total")
                rejected["past_deadline"] = rejected.get("past_deadline", 0) + 1
                self.store.advance(
                    job.job_id,
                    cadence.next_due(
                        job.camera_id,
                        job.interval_seconds,
                        moment,
                        policy=self._policy(),
                    ),
                )
                continue
            cap = self.pool_caps.get(job.pool)
            if cap is not None and pool_counts.get(job.pool, 0) >= cap:
                rejected["pool_quota"] = rejected.get("pool_quota", 0) + 1
                continue
            if job.attempts >= self.settings.max_attempts:
                self.store.park(job.job_id, "max_attempts")
                parked.append(job.job_id)
                self.metrics.increment("parked_total")
                continue
            lease = self.store.claim(
                job.job_id, self.settings.owner_id, moment, self.settings.lease_seconds
            )
            if lease is None:
                skipped.append(job.job_id)
                self.metrics.increment("skipped_total")
                continue
            claimed.append(job.job_id)
            self.metrics.increment("claimed_total")
            capacity -= 1
            pool_counts[job.pool] = pool_counts.get(job.pool, 0) + 1
            with self._lock:
                self._inflight[lease.token] = lease
                self._inflight_pool[lease.token] = job.pool
            self._executor.submit(self._execute, lease)

        for reason, count in rejected.items():
            self.metrics.reject(reason, count)
        self._refresh_gauges(moment)
        self.last_tick_at = moment
        return TickReport(
            now=moment,
            reclaimed=tuple(reclaimed),
            claimed=tuple(claimed),
            expired=tuple(expired),
            skipped=tuple(skipped),
            parked=tuple(parked),
            rejected=rejected,
            inflight=inflight + len(claimed),
        )

    def _policy(self) -> cadence.JitterPolicy:
        return cadence.JitterPolicy(
            window_seconds=self.settings.jitter_window_seconds,
            ratio=self.settings.jitter_ratio,
        )

    def _execute(self, lease: Lease) -> None:
        now = self._clock()
        started_after_due = now - lease.job.next_due_at
        self.metrics.increment("started_total")
        outcome = "completed"
        try:
            self.handler(lease.job)
        except Exception as exc:  # noqa: BLE001 - a job failure must not kill the pool
            outcome = "failed"
            self.last_error = f"{lease.job.job_id}: {exc}"
            self.metrics.increment("failed_total")
        finally:
            finish = self._clock()
            if outcome == "completed":
                self.metrics.increment("completed_total")
            if started_after_due > 0:
                self.metrics.increment("late_total")
            next_due = (
                cadence.next_due(
                    lease.job.camera_id,
                    lease.job.interval_seconds,
                    finish,
                    policy=self._policy(),
                )
                if outcome == "completed"
                else cadence.due_after_miss(
                    lease.job.camera_id,
                    lease.job.interval_seconds,
                    finish,
                    policy=self._policy(),
                )
            )
            released = self.store.release(
                lease,
                next_due_at=next_due,
                now=finish,
                outcome=outcome,
                # The claim already counted this attempt. A completed job must
                # start the next interval with a full retry budget, otherwise
                # every healthy recurring job parks after max_attempts runs.
                attempts_delta=-lease.job.attempts if outcome == "completed" else 0,
            )
            if not released:
                self.metrics.increment("lease_lost_total")
            with self._lock:
                self._inflight.pop(lease.token, None)
                self._inflight_pool.pop(lease.token, None)
                self._stalled.discard(lease.token)
            self._refresh_gauges(finish)

    def _refresh_gauges(self, now: float) -> None:
        with self._lock:
            inflight = len(self._inflight)
        try:
            depth = self.store.queue_depth(now)
        except Exception:  # noqa: BLE001 - metrics must not fail the tick
            depth = 0
        self.metrics.set_capacity(
            inflight=inflight, max_in_flight=self.settings.max_in_flight, ready_depth=depth
        )

    # -- inspection --------------------------------------------------------

    def wait_idle(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if not self._inflight:
                    return True
            time.sleep(0.01)
        return False

    def inflight(self) -> int:
        with self._lock:
            return len(self._inflight)

    def status(self) -> dict[str, object]:
        snapshot = self.metrics.snapshot()
        return {
            "enabled": self.settings.enabled,
            "owner": self.settings.owner_id,
            "backend": self.settings.backend,
            "inflight": snapshot.inflight,
            "maxInFlight": snapshot.max_in_flight,
            "readyDepth": snapshot.ready_depth,
            "leaseSeconds": self.settings.lease_seconds,
            "heartbeatSeconds": self.settings.heartbeat_seconds,
            "jitterSeconds": self.settings.jitter_window_seconds,
            "lastTickAt": self.last_tick_at,
            "lastError": self.last_error,
            "metrics": {
                "due": snapshot.due_total,
                "claimed": snapshot.claimed_total,
                "started": snapshot.started_total,
                "completed": snapshot.completed_total,
                "failed": snapshot.failed_total,
                "expired": snapshot.expired_total,
                "skipped": snapshot.skipped_total,
                "reclaimed": snapshot.reclaimed_total,
                "parked": snapshot.parked_total,
                "rejected": dict(snapshot.rejected_total),
            },
        }
