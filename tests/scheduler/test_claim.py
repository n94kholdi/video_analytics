"""Atomic claim: one job, one owner, even under concurrency and two replicas."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

from app.scheduler.lease import Job
from app.scheduler.service import Scheduler
from app.scheduler.store import InMemoryLeaseStore, SqlLeaseStore


def _job(camera: str, due: float) -> Job:
    return Job(
        job_id=camera,
        pool="fruit",
        interval_seconds=300,
        next_due_at=due,
        payload={"camera_id": camera},
    )


def test_second_claim_is_refused_while_lease_is_live(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1", 100.0))
    first = store.claim("cam-1", "owner-a", 100.0, 30.0)
    assert first is not None
    assert store.claim("cam-1", "owner-b", 100.0, 30.0) is None
    assert store.due_jobs(100.0, limit=10) == []


def test_claim_is_refused_before_due_time(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1", 200.0))
    assert store.claim("cam-1", "owner-a", 100.0, 30.0) is None


def test_concurrent_claims_yield_exactly_one_winner_per_job(
    store: InMemoryLeaseStore,
) -> None:
    due = 100.0
    for index in range(80):
        store.upsert_job(_job(f"cam-{index:03d}", due))

    winners: list[str] = []
    winners_lock = threading.Lock()
    errors: list[BaseException] = []

    def worker(owner: str) -> None:
        try:
            for _ in range(20):
                for job in store.due_jobs(due, limit=80):
                    lease = store.claim(job.job_id, owner, due, 60.0)
                    if lease is not None:
                        with winners_lock:
                            winners.append(lease.job.job_id)
        except BaseException as exc:  # noqa: BLE001 - surface to the assertion
            errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, [f"owner-{index}" for index in range(8)]))

    assert not errors
    assert len(winners) == 80
    assert len(set(winners)) == 80


def test_two_scheduler_replicas_on_one_sqlite_file_claim_once(
    sqlite_store: SqlLeaseStore, clock
) -> None:
    for index in range(80):
        sqlite_store.upsert_job(_job(f"cam-{index:03d}", clock.now))

    executed: list[str] = []
    executed_lock = threading.Lock()

    def handler(job: Job) -> None:
        with executed_lock:
            executed.append(job.job_id)

    from app.scheduler.settings import SchedulerSettings

    replica_a = Scheduler(
        sqlite_store,
        SchedulerSettings(
            enabled=True,
            backend="sqlite",
            owner_id="replica-a",
            max_in_flight=16,
            max_claims_per_tick=40,
        ),
        handler,
        clock=clock,
    )
    replica_b = Scheduler(
        sqlite_store,
        SchedulerSettings(
            enabled=True,
            backend="sqlite",
            owner_id="replica-b",
            max_in_flight=16,
            max_claims_per_tick=40,
        ),
        handler,
        clock=clock,
    )

    report_a, report_b = replica_a.tick(clock.now), replica_b.tick(clock.now)
    replica_a.wait_idle(10)
    replica_b.wait_idle(10)
    for _ in range(40):
        replica_a.tick(clock.now)
        replica_a.wait_idle(10)
        if sqlite_store.queue_depth(clock.now) == 0:
            break

    assert len(set(executed)) == 80
    assert len(executed) == 80
    assert set(report_a.claimed).isdisjoint(report_b.claimed)
    assert len(report_a.claimed) + len(report_b.claimed) == 32


def test_claim_refused_for_disabled_job(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1", 100.0))
    store.park("cam-1", "max_attempts")
    assert store.claim("cam-1", "owner-a", 100.0, 30.0) is None
