"""Admission control: max in-flight, deadline, quota, and bounded attempts."""

from __future__ import annotations

import threading

from app.scheduler.lease import Job
from app.scheduler.service import Scheduler
from app.scheduler.store import InMemoryLeaseStore


def _job(camera: str, due: float, attempts: int = 0) -> Job:
    return Job(
        job_id=camera,
        pool="fruit",
        interval_seconds=300,
        next_due_at=due,
        payload={"camera_id": camera},
        attempts=attempts,
    )


def test_max_in_flight_is_a_hard_ceiling(scheduler_factory) -> None:
    store = InMemoryLeaseStore()
    due = 100.0
    for index in range(20):
        store.upsert_job(_job(f"cam-{index:02d}", due))

    release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def handler(job: Job) -> None:
        with started_lock:
            started.append(job.job_id)
        release.wait(5.0)

    scheduler = scheduler_factory(store, handler=handler, max_in_flight=3)
    report = scheduler.tick(due)

    assert len(report.claimed) == 3
    assert report.rejected["in_flight"] == 17
    assert scheduler.inflight() == 3
    for _ in range(200):
        if len(started) == 3:
            break
        threading.Event().wait(0.01)
    assert len(started) == 3

    release.set()
    assert scheduler.wait_idle(5.0)
    second = scheduler.tick(due)
    assert len(second.claimed) == 3
    # 17 refused in the first tick, 14 in the second (3 of 17 got capacity).
    assert scheduler.metrics.snapshot().rejected_total["in_flight"] == 31
    scheduler._executor.shutdown(wait=False)


def test_late_job_past_deadline_is_skipped_and_advanced(scheduler_factory, clock) -> None:
    store = InMemoryLeaseStore()
    store.upsert_job(_job("cam-late", clock.now - 200))
    executed: list[str] = []
    scheduler = scheduler_factory(store, handler=lambda job: executed.append(job.job_id))

    report = scheduler.tick(clock.now)
    scheduler.wait_idle(5)

    assert report.claimed == ()
    assert report.expired == ("cam-late",)
    assert report.rejected["past_deadline"] == 1
    assert executed == []
    job = store.get_job("cam-late")
    assert job is not None and job.next_due_at > clock.now
    assert scheduler.metrics.snapshot().expired_total == 1


def test_pool_quota_refuses_extra_jobs(scheduler_factory, clock) -> None:
    store = InMemoryLeaseStore()
    for index in range(5):
        store.upsert_job(_job(f"cam-{index}", clock.now))

    release = threading.Event()
    scheduler = scheduler_factory(
        store, handler=lambda job: release.wait(5.0), pool_caps={"fruit": 2}
    )
    report = scheduler.tick(clock.now)
    release.set()
    scheduler.wait_idle(5)

    assert len(report.claimed) == 2
    assert report.rejected["pool_quota"] == 3
    scheduler._executor.shutdown(wait=False)


def test_job_over_max_attempts_is_parked(scheduler_factory, clock) -> None:
    store = InMemoryLeaseStore()
    store.upsert_job(_job("cam-poison", clock.now, attempts=3))

    scheduler = scheduler_factory(store, handler=lambda job: None)
    report = scheduler.tick(clock.now)

    assert report.parked == ("cam-poison",)
    job = store.get_job("cam-poison")
    assert job is not None and job.enabled is False


def test_failed_job_is_retried_once_inside_the_jitter_window(
    scheduler_factory, clock
) -> None:
    store = InMemoryLeaseStore()
    store.upsert_job(_job("cam-fail", clock.now))
    calls: list[str] = []

    def handler(job: Job) -> None:
        calls.append(job.job_id)
        raise RuntimeError("model crashed")

    scheduler = scheduler_factory(store, handler=handler)
    scheduler.tick(clock.now)
    scheduler.wait_idle(5)

    job = store.get_job("cam-fail")
    assert calls == ["cam-fail"]
    assert job is not None
    assert job.attempts == 1
    assert job.next_due_at > clock.now
    assert job.next_due_at <= clock.now + 60.5
    assert scheduler.metrics.snapshot().failed_total == 1


def test_successful_job_never_exhausts_attempt_budget(
    scheduler_factory, clock
) -> None:
    store = InMemoryLeaseStore()
    store.upsert_job(_job("cam-steady", clock.now))
    scheduler = scheduler_factory(store, handler=lambda job: None)

    for _ in range(6):
        scheduler.tick(clock.now)
        assert scheduler.wait_idle(5)
        job = store.get_job("cam-steady")
        assert job is not None and job.enabled is True
        clock.now = job.next_due_at + 1

    job = store.get_job("cam-steady")
    assert job is not None and job.enabled is True
    assert job.attempts == 0
    assert scheduler.metrics.snapshot().parked_total == 0


def test_status_reports_capacity_and_counts(scheduler_factory, clock) -> None:
    store = InMemoryLeaseStore()
    store.upsert_job(_job("cam-1", clock.now))
    scheduler = scheduler_factory(store, handler=lambda job: None, max_in_flight=6)
    scheduler.tick(clock.now)
    scheduler.wait_idle(5)

    status = scheduler.status()
    assert status["maxInFlight"] == 6
    assert status["inflight"] == 0
    assert status["metrics"]["claimed"] == 1
    assert status["metrics"]["completed"] == 1
