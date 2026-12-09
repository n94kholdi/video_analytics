"""Lease stores for the central scheduler.

Two implementations:

- ``InMemoryLeaseStore``: reference semantics, used by unit tests.
- ``SqlLeaseStore``: durable leases in SQLite (local, crash test) or PostgreSQL
  (production analytics database).

Both use the same compare-and-set claim: an ``UPDATE`` guarded by
``next_due_at <= now`` and ``owner IS NULL OR lease_expires_at <= now``. The
database row lock makes the claim atomic, so two replicas cannot both win.

The tables are owned by the scheduler, not by Prisma. They are additive and
live in the analytics database (``scheduler_job``). No existing table is
altered. Applying the DDL is a separate, explicit step: see
``docs/architecture/adr/ADR-003-scheduler.md``.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
import sqlite3
import threading
from typing import Any, Mapping

from app.scheduler.lease import Job, Lease, LeaseLost, new_token

_TABLE = "scheduler_job"

_SQLITE_DDL = f"""
CREATE TABLE IF NOT EXISTS {_TABLE} (
    job_id TEXT PRIMARY KEY,
    pool TEXT NOT NULL,
    interval_seconds REAL NOT NULL,
    next_due_at REAL NOT NULL,
    payload TEXT NOT NULL DEFAULT '{{}}',
    enabled INTEGER NOT NULL DEFAULT 1,
    owner TEXT,
    token TEXT,
    lease_expires_at REAL,
    claimed_at REAL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_started_at REAL,
    last_finished_at REAL,
    last_outcome TEXT,
    parked_reason TEXT
);
CREATE INDEX IF NOT EXISTS {_TABLE}_due_idx
    ON {_TABLE} (enabled, next_due_at, lease_expires_at);
"""

_POSTGRES_DDL = f"""
CREATE TABLE IF NOT EXISTS {_TABLE} (
    job_id TEXT PRIMARY KEY,
    pool TEXT NOT NULL,
    interval_seconds DOUBLE PRECISION NOT NULL,
    next_due_at DOUBLE PRECISION NOT NULL,
    payload TEXT NOT NULL DEFAULT '{{}}',
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    owner TEXT,
    token TEXT,
    lease_expires_at DOUBLE PRECISION,
    claimed_at DOUBLE PRECISION,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_started_at DOUBLE PRECISION,
    last_finished_at DOUBLE PRECISION,
    last_outcome TEXT,
    parked_reason TEXT
);
CREATE INDEX IF NOT EXISTS {_TABLE}_due_idx
    ON {_TABLE} (enabled, next_due_at, lease_expires_at);
"""

_COLUMNS = (
    "job_id, pool, interval_seconds, next_due_at, payload, enabled, owner, token, "
    "lease_expires_at, claimed_at, attempts"
)


def _decode(row: tuple[Any, ...]) -> Job:
    (
        job_id,
        pool,
        interval_seconds,
        next_due_at,
        payload,
        enabled,
        owner,
        _token,
        lease_expires_at,
        _claimed_at,
        attempts,
    ) = row
    try:
        decoded: Mapping[str, Any] = json.loads(payload or "{}")
    except json.JSONDecodeError:
        decoded = {}
    return Job(
        job_id=str(job_id),
        pool=str(pool),
        interval_seconds=float(interval_seconds),
        next_due_at=float(next_due_at),
        payload=decoded,
        attempts=int(attempts),
        enabled=bool(enabled),
        owner=str(owner) if owner is not None else None,
        lease_expires_at=float(lease_expires_at) if lease_expires_at is not None else None,
    )


class InMemoryLeaseStore:
    """Single-process store with identical claim semantics to the SQL one."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._tokens: dict[str, str] = {}

    def upsert_job(self, job: Job) -> None:
        with self._lock:
            existing = self._jobs.get(job.job_id)
            if existing is None:
                self._jobs[job.job_id] = job
                return
            self._jobs[job.job_id] = replace(
                existing,
                pool=job.pool,
                interval_seconds=job.interval_seconds,
                next_due_at=job.next_due_at,
                payload=job.payload,
                enabled=job.enabled,
            )

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def due_jobs(self, now: float, *, limit: int) -> list[Job]:
        with self._lock:
            due = [
                job
                for job in self._jobs.values()
                if job.enabled and job.next_due_at <= now and job.owner is None
            ]
        due.sort(key=lambda job: (job.next_due_at, job.job_id))
        return due[:limit]

    def claim(self, job_id: str, owner: str, now: float, lease_seconds: float) -> Lease | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not job.enabled or job.next_due_at > now:
                return None
            if job.owner is not None and (job.lease_expires_at or 0.0) > now:
                return None
            token = new_token()
            attempt = job.attempts + 1
            leased = replace(
                job,
                owner=owner,
                lease_expires_at=now + lease_seconds,
                attempts=attempt,
            )
            self._jobs[job_id] = leased
            self._tokens[job_id] = token
            return Lease(
                job=leased,
                owner=owner,
                token=token,
                claimed_at=now,
                expires_at=now + lease_seconds,
                attempt=attempt,
            )

    def heartbeat(self, lease: Lease, now: float, lease_seconds: float) -> Lease:
        with self._lock:
            job = self._jobs.get(lease.job.job_id)
            if (
                job is None
                or self._tokens.get(lease.job.job_id) != lease.token
                or job.owner != lease.owner
                or (job.lease_expires_at or 0.0) <= now
            ):
                raise LeaseLost(f"lease for {lease.job.job_id} is no longer held")
            expires = now + lease_seconds
            self._jobs[lease.job.job_id] = replace(job, lease_expires_at=expires)
            return lease.renewed(expires)

    def release(
        self,
        lease: Lease,
        *,
        next_due_at: float,
        now: float,
        outcome: str,
        attempts_delta: int = 0,
    ) -> bool:
        with self._lock:
            job = self._jobs.get(lease.job.job_id)
            if job is None or self._tokens.get(lease.job.job_id) != lease.token:
                return False
            self._jobs[lease.job.job_id] = replace(
                job,
                next_due_at=next_due_at,
                owner=None,
                lease_expires_at=None,
                attempts=max(0, job.attempts + attempts_delta),
            )
            self._tokens.pop(lease.job.job_id, None)
            return True

    def reclaim_expired(self, now: float, *, next_due_at: float | None = None) -> list[Job]:
        reclaimed: list[Job] = []
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.owner is None or (job.lease_expires_at or 0.0) > now:
                    continue
                updated = replace(
                    job,
                    next_due_at=now if next_due_at is None else next_due_at,
                    owner=None,
                    lease_expires_at=None,
                )
                self._jobs[job_id] = updated
                self._tokens.pop(job_id, None)
                reclaimed.append(updated)
        reclaimed.sort(key=lambda job: job.job_id)
        return reclaimed

    def active_leases(self, now: float) -> list[Lease]:
        with self._lock:
            return [
                Lease(
                    job=job,
                    owner=job.owner or "",
                    token=self._tokens.get(job.job_id, ""),
                    claimed_at=0.0,
                    expires_at=job.lease_expires_at or 0.0,
                    attempt=job.attempts,
                )
                for job in self._jobs.values()
                if job.owner is not None and (job.lease_expires_at or 0.0) > now
            ]

    def advance(self, job_id: str, next_due_at: float) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(job, next_due_at=next_due_at)

    def park(self, job_id: str, reason: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(
                    job, enabled=False, owner=None, lease_expires_at=None
                )

    def queue_depth(self, now: float) -> int:
        return len(self.due_jobs(now, limit=1_000_000))

    def all_jobs(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: job.job_id)


class SqlLeaseStore:
    """Durable lease store. ``dialect`` is ``sqlite`` or ``postgres``."""

    def __init__(
        self,
        dsn: str,
        *,
        dialect: str = "sqlite",
        auto_schema: bool = False,
    ) -> None:
        if dialect not in {"sqlite", "postgres"}:
            raise ValueError(f"unknown dialect {dialect!r}")
        self.dialect = dialect
        self.dsn = dsn
        self._lock = threading.RLock()
        self._p = "?" if dialect == "sqlite" else "%s"
        if dialect == "sqlite":
            directory = os.path.dirname(os.path.abspath(dsn))
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._conn = sqlite3.connect(
                dsn, check_same_thread=False, isolation_level=None, timeout=10.0
            )
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute("PRAGMA busy_timeout=10000")
        else:
            try:
                import psycopg  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "postgres scheduler backend requires the 'psycopg' extra"
                ) from exc
            self._conn = psycopg.connect(dsn, autocommit=True)
        if auto_schema:
            self.apply_schema()

    def apply_schema(self) -> None:
        ddl = _SQLITE_DDL if self.dialect == "sqlite" else _POSTGRES_DDL
        with self._lock:
            if self.dialect == "sqlite":
                self._conn.executescript(ddl)
                return
            cursor = self._conn.cursor()
            cursor.execute(ddl)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001 - close must not raise on shutdown
                pass

    # -- internals ---------------------------------------------------------

    def _fetch(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return cursor.fetchall()

    def _bool_sql(self, value: bool) -> str:
        """Boolean literal per dialect: Postgres has a real boolean type."""

        if self.dialect == "postgres":
            return "TRUE" if value else "FALSE"
        return "1" if value else "0"

    def _clamp_sql(self, low: int, expression: str) -> str:
        """Scalar clamp: SQLite has ``MAX(a, b)``, Postgres needs GREATEST."""

        name = "GREATEST" if self.dialect == "postgres" else "MAX"
        return f"{name}({low}, {expression})"

    def _write(self, sql: str, params: tuple[Any, ...]) -> int:
        if self.dialect == "sqlite":
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(sql, params)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return int(cursor.rowcount)
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return int(cursor.rowcount)

    def _select_job(self, job_id: str) -> Job | None:
        rows = self._fetch(
            f"SELECT {_COLUMNS} FROM {_TABLE} WHERE job_id = {self._p}", (job_id,)
        )
        return _decode(rows[0]) if rows else None

    # -- contract ----------------------------------------------------------

    def upsert_job(self, job: Job) -> None:
        payload = json.dumps(dict(job.payload), sort_keys=True)
        with self._lock:
            exists = self._fetch(
                f"SELECT job_id FROM {_TABLE} WHERE job_id = {self._p}", (job.job_id,)
            )
            if not exists:
                self._write(
                    f"INSERT INTO {_TABLE} "
                    f"(job_id, pool, interval_seconds, next_due_at, payload, enabled) "
                    f"VALUES ({self._p}, {self._p}, {self._p}, {self._p}, {self._p}, {self._p})",
                    (
                        job.job_id,
                        job.pool,
                        job.interval_seconds,
                        job.next_due_at,
                        payload,
                        bool(job.enabled),
                    ),
                )
                return
            self._write(
                f"UPDATE {_TABLE} SET pool = {self._p}, interval_seconds = {self._p}, "
                f"next_due_at = {self._p}, payload = {self._p}, enabled = {self._p} "
                f"WHERE job_id = {self._p}",
                (
                    job.pool,
                    job.interval_seconds,
                    job.next_due_at,
                    payload,
                    bool(job.enabled),
                    job.job_id,
                ),
            )

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            return self._select_job(job_id)

    def due_jobs(self, now: float, *, limit: int) -> list[Job]:
        with self._lock:
            rows = self._fetch(
                f"SELECT {_COLUMNS} FROM {_TABLE} "
                f"WHERE enabled = {self._bool_sql(True)} AND next_due_at <= {self._p} AND owner IS NULL "
                f"ORDER BY next_due_at ASC, job_id ASC LIMIT {self._p}",
                (now, max(1, int(limit))),
            )
        return [_decode(row) for row in rows]

    def claim(self, job_id: str, owner: str, now: float, lease_seconds: float) -> Lease | None:
        token = new_token()
        with self._lock:
            updated = self._write(
                f"UPDATE {_TABLE} SET owner = {self._p}, token = {self._p}, "
                f"lease_expires_at = {self._p}, claimed_at = {self._p}, "
                f"attempts = attempts + 1 "
                f"WHERE job_id = {self._p} AND enabled = {self._bool_sql(True)} AND next_due_at <= {self._p} "
                f"AND (owner IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= {self._p})",
                (owner, token, now + lease_seconds, now, job_id, now, now),
            )
            if updated != 1:
                return None
            job = self._select_job(job_id)
        if job is None:
            return None
        return Lease(
            job=job,
            owner=owner,
            token=token,
            claimed_at=now,
            expires_at=now + lease_seconds,
            attempt=job.attempts,
        )

    def heartbeat(self, lease: Lease, now: float, lease_seconds: float) -> Lease:
        with self._lock:
            updated = self._write(
                f"UPDATE {_TABLE} SET lease_expires_at = {self._p} "
                f"WHERE job_id = {self._p} AND token = {self._p} AND owner = {self._p} "
                f"AND lease_expires_at > {self._p}",
                (now + lease_seconds, lease.job.job_id, lease.token, lease.owner, now),
            )
            if updated != 1:
                raise LeaseLost(f"lease for {lease.job.job_id} is no longer held")
        return lease.renewed(now + lease_seconds)

    def release(
        self,
        lease: Lease,
        *,
        next_due_at: float,
        now: float,
        outcome: str,
        attempts_delta: int = 0,
    ) -> bool:
        with self._lock:
            updated = self._write(
                f"UPDATE {_TABLE} SET owner = NULL, token = NULL, lease_expires_at = NULL, "
                f"next_due_at = {self._p}, last_finished_at = {self._p}, "
                f"last_outcome = {self._p}, attempts = {self._clamp_sql(0, f'attempts + {self._p}')} "
                f"WHERE job_id = {self._p} AND token = {self._p}",
                (
                    next_due_at,
                    now,
                    outcome,
                    int(attempts_delta),
                    lease.job.job_id,
                    lease.token,
                ),
            )
        return updated == 1

    def reclaim_expired(self, now: float, *, next_due_at: float | None = None) -> list[Job]:
        target = now if next_due_at is None else next_due_at
        with self._lock:
            rows = self._fetch(
                f"SELECT job_id, token FROM {_TABLE} "
                f"WHERE owner IS NOT NULL AND lease_expires_at IS NOT NULL "
                f"AND lease_expires_at <= {self._p}",
                (now,),
            )
            reclaimed: list[Job] = []
            for job_id, token in rows:
                updated = self._write(
                    f"UPDATE {_TABLE} SET owner = NULL, token = NULL, "
                    f"lease_expires_at = NULL, next_due_at = {self._p}, "
                    f"last_outcome = {self._p} "
                    f"WHERE job_id = {self._p} AND token = {self._p} "
                    f"AND lease_expires_at <= {self._p}",
                    (target, "reclaimed", job_id, token, now),
                )
                if updated == 1:
                    job = self._select_job(str(job_id))
                    if job is not None:
                        reclaimed.append(job)
        return reclaimed

    def active_leases(self, now: float) -> list[Lease]:
        with self._lock:
            rows = self._fetch(
                f"SELECT {_COLUMNS} FROM {_TABLE} "
                f"WHERE owner IS NOT NULL AND lease_expires_at > {self._p}",
                (now,),
            )
        leases: list[Lease] = []
        for row in rows:
            job = _decode(row)
            leases.append(
                Lease(
                    job=job,
                    owner=job.owner or "",
                    token="",
                    claimed_at=0.0,
                    expires_at=job.lease_expires_at or 0.0,
                    attempt=job.attempts,
                )
            )
        return leases

    def advance(self, job_id: str, next_due_at: float) -> None:
        with self._lock:
            self._write(
                f"UPDATE {_TABLE} SET next_due_at = {self._p} WHERE job_id = {self._p}",
                (next_due_at, job_id),
            )

    def park(self, job_id: str, reason: str) -> None:
        with self._lock:
            self._write(
                f"UPDATE {_TABLE} SET enabled = {self._bool_sql(False)}, owner = NULL, token = NULL, "
                f"lease_expires_at = NULL, parked_reason = {self._p} "
                f"WHERE job_id = {self._p}",
                (reason, job_id),
            )

    def queue_depth(self, now: float) -> int:
        with self._lock:
            rows = self._fetch(
                f"SELECT COUNT(*) FROM {_TABLE} "
                f"WHERE enabled = {self._bool_sql(True)} AND next_due_at <= {self._p} AND owner IS NULL",
                (now,),
            )
        return int(rows[0][0]) if rows else 0
