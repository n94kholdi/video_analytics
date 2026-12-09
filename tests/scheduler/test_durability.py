"""Crash recovery: an owner death must not lose a job or double-claim it.

The durable store is SQLite in these tests because the analytics PostgreSQL
instance is not available locally. The SQL statement is the same shape
(``UPDATE ... WHERE owner IS NULL OR lease_expires_at <= now``), and the
PostgreSQL DDL is shipped in ``app/scheduler/migrations/001_scheduler.sql``.
"""

from __future__ import annotations

import pathlib

from app.scheduler.lease import Job
from app.scheduler.service import Scheduler
from app.scheduler.settings import SchedulerSettings
from app.scheduler.store import SqlLeaseStore


def _job(camera: str, due: float) -> Job:
    return Job(
        job_id=camera,
        pool="fruit",
        interval_seconds=300,
        next_due_at=due,
        payload={"camera_id": camera},
    )


def _settings(owner: str) -> SchedulerSettings:
    return SchedulerSettings(
        enabled=True,
        backend="sqlite",
        owner_id=owner,
        lease_seconds=30.0,
        heartbeat_seconds=10.0,
        jitter_window_seconds=60.0,
        jitter_ratio=0.1,
    )


def _seed(store: SqlLeaseStore, now: float, cameras: int = 80) -> None:
    for index in range(cameras):
        store.upsert_job(_job(f"cam-{index:03d}", now))


def _drain(scheduler: Scheduler, store: SqlLeaseStore, now: float, rounds: int = 40) -> None:
    for _ in range(rounds):
        scheduler.tick(now)
        scheduler.wait_idle(10)
        if store.queue_depth(now) == 0 and scheduler.inflight() == 0:
            return


def test_a_crashed_owner_loses_no_job(tmp_path: pathlib.Path, clock) -> None:
    path = str(tmp_path / "scheduler.sqlite3")
    first = SqlLeaseStore(path, auto_schema=True)
    _seed(first, clock.now)

    for job in first.due_jobs(clock.now, limit=100):
        assert first.claim(job.job_id, "owner-dead", clock.now, 30.0) is not None
    # Simulate a hard kill: no release, no heartbeat, no completion.
    first.close()

    clock.advance(31)
    second = SqlLeaseStore(path)
    executed: list[str] = []
    recovered = Scheduler(
        second,
        _settings("owner-alive"),
        lambda job: executed.append(job.job_id),
        clock=clock,
    )
    _drain(recovered, second, clock.now)

    assert len(executed) == 80
    assert len(set(executed)) == 80
    assert recovered.metrics.snapshot().reclaimed_total == 80
    second.close()


def test_claim_survives_a_new_store_instance(tmp_path: pathlib.Path, clock) -> None:
    path = str(tmp_path / "scheduler.sqlite3")
    first = SqlLeaseStore(path, auto_schema=True)
    _seed(first, clock.now, cameras=1)
    lease = first.claim("cam-000", "owner-a", clock.now, 30.0)
    assert lease is not None
    first.close()

    second = SqlLeaseStore(path)
    job = second.get_job("cam-000")
    assert job is not None and job.owner == "owner-a"
    assert second.claim("cam-000", "owner-b", clock.now + 10, 30.0) is None
    second.close()


def test_crash_after_execution_retries_once_and_never_loses(
    tmp_path: pathlib.Path, clock
) -> None:
    path = str(tmp_path / "scheduler.sqlite3")
    store = SqlLeaseStore(path, auto_schema=True)
    _seed(store, clock.now, cameras=1)

    lease = store.claim("cam-000", "owner-dead", clock.now, 30.0)
    assert lease is not None
    attempted: list[str] = [lease.job.job_id]  # work ran, then the process died

    clock.advance(31)
    recovered = Scheduler(
        store,
        _settings("owner-alive"),
        lambda job: attempted.append(job.job_id),
        clock=clock,
    )
    recovered.tick(clock.now)
    assert recovered.wait_idle(10)

    job = store.get_job("cam-000")
    assert job is not None
    # A completed run resets the retry budget; the crash was already counted
    # before the second claim.
    assert job.attempts == 0
    assert job.owner is None
    # At-least-once: the unknown-outcome job ran twice, and it was not lost.
    assert attempted == ["cam-000", "cam-000"]
    store.close()


def test_two_recovery_replicas_do_not_double_claim_after_a_crash(
    tmp_path: pathlib.Path, clock
) -> None:
    path = str(tmp_path / "scheduler.sqlite3")
    store = SqlLeaseStore(path, auto_schema=True)
    _seed(store, clock.now)
    for job in store.due_jobs(clock.now, limit=100):
        store.claim(job.job_id, "owner-dead", clock.now, 30.0)

    clock.advance(31)
    executed: list[str] = []
    replica_a = Scheduler(
        store, _settings("owner-a"), lambda job: executed.append(job.job_id), clock=clock
    )
    replica_b = Scheduler(
        store, _settings("owner-b"), lambda job: executed.append(job.job_id), clock=clock
    )
    report_a = replica_a.tick(clock.now)
    report_b = replica_b.tick(clock.now)
    replica_a.wait_idle(10)
    replica_b.wait_idle(10)
    _drain(replica_a, store, clock.now)

    assert set(report_a.claimed).isdisjoint(report_b.claimed)
    assert len(set(executed)) == len(executed)
    assert len(set(executed)) == 80
    store.close()
