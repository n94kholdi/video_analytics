"""Lease lifecycle: heartbeat, expiry, reclaim, and no double completion."""

from __future__ import annotations

import pytest

from app.scheduler.lease import Job, LeaseLost
from app.scheduler.store import InMemoryLeaseStore


def _job(camera: str, due: float = 100.0) -> Job:
    return Job(
        job_id=camera,
        pool="fruit",
        interval_seconds=300,
        next_due_at=due,
        payload={"camera_id": camera},
    )


def test_heartbeat_extends_the_lease(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1"))
    lease = store.claim("cam-1", "owner-a", 100.0, 30.0)
    assert lease is not None
    renewed = store.heartbeat(lease, 120.0, 30.0)
    assert renewed.expires_at == pytest.approx(150.0)
    assert store.claim("cam-1", "owner-b", 140.0, 30.0) is None


def test_expired_lease_can_be_taken_over_and_reclaim_is_idempotent(
    store: InMemoryLeaseStore,
) -> None:
    store.upsert_job(_job("cam-1"))
    assert store.claim("cam-1", "owner-a", 100.0, 30.0) is not None
    assert store.claim("cam-1", "owner-b", 129.0, 30.0) is None
    takeover = store.claim("cam-1", "owner-b", 131.0, 30.0)
    assert takeover is not None
    assert takeover.attempt == 2
    assert store.reclaim_expired(131.0) == []


def test_reclaim_returns_the_job_to_the_ready_pool(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1"))
    assert store.claim("cam-1", "owner-a", 100.0, 30.0) is not None
    reclaimed = store.reclaim_expired(131.0)
    assert [job.job_id for job in reclaimed] == ["cam-1"]
    assert reclaimed[0].next_due_at == pytest.approx(131.0)
    assert store.claim("cam-1", "owner-b", 131.0, 30.0) is not None


def test_heartbeat_after_reclaim_raises_lease_lost(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1"))
    lease = store.claim("cam-1", "owner-a", 100.0, 30.0)
    assert lease is not None
    store.reclaim_expired(200.0)
    with pytest.raises(LeaseLost):
        store.heartbeat(lease, 200.0, 30.0)


def test_release_with_a_stale_token_is_refused(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1"))
    stale = store.claim("cam-1", "owner-a", 100.0, 30.0)
    assert stale is not None
    store.reclaim_expired(200.0)
    fresh = store.claim("cam-1", "owner-b", 200.0, 30.0)
    assert fresh is not None
    assert (
        store.release(stale, next_due_at=500.0, now=200.0, outcome="completed") is False
    )
    assert store.release(fresh, next_due_at=500.0, now=200.0, outcome="completed") is True


def test_reclaim_does_not_touch_live_leases(store: InMemoryLeaseStore) -> None:
    store.upsert_job(_job("cam-1"))
    store.upsert_job(_job("cam-2"))
    first = store.claim("cam-1", "owner-a", 100.0, 30.0)
    assert first is not None
    store.claim("cam-2", "owner-b", 100.0, 1.0)
    reclaimed = store.reclaim_expired(110.0)
    assert [job.job_id for job in reclaimed] == ["cam-2"]
    assert [lease.job.job_id for lease in store.active_leases(110.0)] == ["cam-1"]
