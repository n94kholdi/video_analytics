"""Durable lease contract for scheduled jobs.

A job is a row with a due time. A claim is a compare-and-set that writes an
owner, a token, and an expiry. Ownership is never inferred from process state,
because the process may die at any point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable
from uuid import uuid4


class LeaseLost(RuntimeError):
    """The lease expired or was stolen. The job must not be reported done."""


class CapacityExceeded(RuntimeError):
    """Admission control refused the job before enqueue."""


@dataclass(frozen=True, slots=True)
class Job:
    """One scheduled unit of work. ``payload`` is opaque to the scheduler."""

    job_id: str
    pool: str
    interval_seconds: float
    next_due_at: float
    payload: Mapping[str, Any] = field(default_factory=dict)
    attempts: int = 0
    enabled: bool = True
    owner: str | None = None
    lease_expires_at: float | None = None

    @property
    def camera_id(self) -> str:
        value = self.payload.get("camera_id")
        return str(value) if value is not None else self.job_id

    @property
    def is_leased(self) -> bool:
        return self.owner is not None


@dataclass(frozen=True, slots=True)
class Lease:
    """Proof of ownership handed to the executor."""

    job: Job
    owner: str
    token: str
    claimed_at: float
    expires_at: float
    attempt: int

    def renewed(self, expires_at: float) -> "Lease":
        return Lease(
            job=self.job,
            owner=self.owner,
            token=self.token,
            claimed_at=self.claimed_at,
            expires_at=expires_at,
            attempt=self.attempt,
        )


@runtime_checkable
class LeaseStore(Protocol):
    """Storage contract. Every method is safe to call from several threads."""

    def upsert_job(self, job: Job) -> None: ...

    def get_job(self, job_id: str) -> Job | None: ...

    def due_jobs(self, now: float, *, limit: int) -> list[Job]: ...

    def claim(self, job_id: str, owner: str, now: float, lease_seconds: float) -> Lease | None: ...

    def heartbeat(self, lease: Lease, now: float, lease_seconds: float) -> Lease: ...

    def release(
        self,
        lease: Lease,
        *,
        next_due_at: float,
        now: float,
        outcome: str,
        attempts_delta: int = 0,
    ) -> bool: ...

    def reclaim_expired(self, now: float, *, next_due_at: float | None = None) -> list[Job]: ...

    def active_leases(self, now: float) -> list[Lease]: ...

    def advance(self, job_id: str, next_due_at: float) -> None: ...

    def park(self, job_id: str, reason: str) -> None: ...

    def queue_depth(self, now: float) -> int: ...


def new_token() -> str:
    return uuid4().hex
