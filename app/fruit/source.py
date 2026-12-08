"""Fruit state sources: the Prisma tables or an in-memory twin.

The database stays the source of truth. ``SqlFruitSource`` reads and writes the
existing ``FruitCameraProfile`` and ``FruitSamplingRun`` rows with the same
columns Prisma owns; it adds no migration and no column.

``InMemoryFruitSource`` implements the same contract for tests and for the
synthetic load test, so cadence can be proven without a live Postgres.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from app.fruit.cadence import FruitCadence
from app.fruit.model import (
    ClaimedRun,
    FruitProfile,
    FruitRun,
    RunStatus,
    RunTrigger,
)


@runtime_checkable
class FruitSource(Protocol):
    """State contract shared by the SQL and in-memory implementations."""

    def claim_due(self, now: float, limit: int) -> list[ClaimedRun]: ...

    def claim_manual(self, now: float, limit: int) -> list[ClaimedRun]: ...

    def mark_run_succeeded(self, run_id: str, now: float) -> None: ...

    def mark_run_failed(self, run_id: str, error: str, now: float) -> None: ...

    def mark_profile_success(self, camera_id: str, now: float) -> None: ...

    def mark_profile_failure(self, camera_id: str, error: str, now: float) -> None: ...

    def profile(self, camera_id: str) -> FruitProfile | None: ...


# ---------------------------------------------------------------------------
# In-memory twin
# ---------------------------------------------------------------------------


@dataclass
class ProfileState:
    profile: FruitProfile
    next_due_at: float | None
    last_scheduled_at: float | None = None
    last_success_at: float | None = None
    last_failure_at: float | None = None
    consecutive_failures: int = 0
    last_error: str | None = None


@dataclass
class InMemoryFruitSource:
    """Deterministic source for tests. Claim is atomic under one lock."""

    cadence: FruitCadence = field(default_factory=FruitCadence)
    _profiles: dict[str, ProfileState] = field(default_factory=dict)
    _runs: dict[str, FruitRun] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    # -- fixtures ----------------------------------------------------------

    def add_profile(
        self,
        profile: FruitProfile,
        *,
        next_due_at: float | None = None,
    ) -> None:
        with self._lock:
            self._profiles[profile.camera_id] = ProfileState(
                profile=profile, next_due_at=next_due_at
            )

    def add_manual_run(
        self,
        camera_id: str,
        *,
        scheduled_for: float,
        quality_requested: bool = True,
        run_id: str | None = None,
    ) -> FruitRun:
        profile = self.profile(camera_id)
        if profile is None:
            raise KeyError(f"no profile for camera {camera_id!r}")
        run = FruitRun(
            run_id=run_id or uuid4().hex,
            camera_id=camera_id,
            trigger=RunTrigger.MANUAL,
            status=RunStatus.QUEUED,
            scheduled_for=scheduled_for,
            started_at=None,
            count_interval_minutes=profile.count_interval_minutes,
            quality_interval_minutes=profile.quality_interval_minutes,
            quality_requested=quality_requested,
        )
        with self._lock:
            self._runs[run.run_id] = run
        return run

    def runs(self) -> list[FruitRun]:
        with self._lock:
            return list(self._runs.values())

    def run(self, run_id: str) -> FruitRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def state(self, camera_id: str) -> ProfileState:
        return self._profiles[camera_id]

    # -- contract ----------------------------------------------------------

    def profile(self, camera_id: str) -> FruitProfile | None:
        state = self._profiles.get(camera_id)
        return None if state is None else state.profile

    def claim_due(self, now: float, limit: int) -> list[ClaimedRun]:
        claimed: list[ClaimedRun] = []
        with self._lock:
            due = sorted(
                (
                    state
                    for state in self._profiles.values()
                    if state.profile.enabled
                    and state.next_due_at is not None
                    and state.next_due_at <= now
                ),
                key=lambda state: state.next_due_at or 0.0,
            )
            for state in due[: max(0, limit)]:
                profile = state.profile
                state.last_scheduled_at = now
                # Advance from now: a missed window is not replayed as a burst.
                state.next_due_at = self.cadence.next_due(profile, now)
                run = self._create_run(profile, now, RunTrigger.SCHEDULED)
                claimed.append(ClaimedRun(run=run, profile=profile))
        return claimed

    def claim_manual(self, now: float, limit: int) -> list[ClaimedRun]:
        claimed: list[ClaimedRun] = []
        with self._lock:
            queued = sorted(
                (
                    run
                    for run in self._runs.values()
                    if run.trigger is RunTrigger.MANUAL and run.status is RunStatus.QUEUED
                ),
                key=lambda run: run.scheduled_for,
            )
            for run in queued[: max(0, limit)]:
                profile = self.profile(run.camera_id)
                if profile is None:
                    self._runs[run.run_id] = replace(run, status=RunStatus.FAILED)
                    continue
                started = replace(run, status=RunStatus.RUNNING, started_at=now)
                self._runs[run.run_id] = started
                claimed.append(ClaimedRun(run=started, profile=profile))
        return claimed

    def mark_run_succeeded(self, run_id: str, now: float) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                self._runs[run_id] = replace(run, status=RunStatus.SUCCEEDED)

    def mark_run_failed(self, run_id: str, error: str, now: float) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is not None:
                self._runs[run_id] = replace(run, status=RunStatus.FAILED)

    def mark_profile_success(self, camera_id: str, now: float) -> None:
        with self._lock:
            state = self._profiles.get(camera_id)
            if state is None:
                return
            state.last_success_at = now
            state.consecutive_failures = 0
            state.last_error = None

    def mark_profile_failure(self, camera_id: str, error: str, now: float) -> None:
        with self._lock:
            state = self._profiles.get(camera_id)
            if state is None:
                return
            state.last_failure_at = now
            state.consecutive_failures += 1
            state.last_error = error

    def _create_run(
        self, profile: FruitProfile, now: float, trigger: RunTrigger
    ) -> FruitRun:
        quality_requested = profile.quality_enabled and self.cadence.quality_due(
            now, profile.count_interval_minutes, profile.quality_interval_minutes
        )
        run = FruitRun(
            run_id=uuid4().hex,
            camera_id=profile.camera_id,
            trigger=trigger,
            status=RunStatus.RUNNING,
            scheduled_for=now,
            started_at=now,
            count_interval_minutes=profile.count_interval_minutes,
            quality_interval_minutes=profile.quality_interval_minutes,
            quality_requested=quality_requested,
        )
        self._runs[run.run_id] = run
        return run


# ---------------------------------------------------------------------------
# SQL source (Prisma tables, no migration)
# ---------------------------------------------------------------------------

_PROFILE_QUERY = """
SELECT p."cameraId", p."palletType", p."corners", p."countIntervalMinutes",
       p."qualityIntervalMinutes", p."qualityEnabled", c."streamUrl"
FROM "FruitCameraProfile" p
JOIN "Camera" c ON c.id = p."cameraId"
WHERE p."cameraId" = {p}
"""

_CLAIM_DUE_SELECT = """
SELECT p."cameraId"
FROM "FruitCameraProfile" p
JOIN "Camera" c ON c.id = p."cameraId"
WHERE p.enabled = TRUE
  AND p."nextDueAt" IS NOT NULL
  AND p."nextDueAt" <= {now}
  AND c."deletedAt" IS NULL
  AND c."streamUrl" IS NOT NULL
ORDER BY p."nextDueAt"
LIMIT {limit}
"""

_CLAIM_MANUAL_SELECT = """
SELECT r.id, r."cameraId", r."scheduledFor", r."countIntervalMinutes",
       r."qualityRequested"
FROM "FruitSamplingRun" r
WHERE r.trigger = {trigger}
  AND r.status = {queued}
ORDER BY r."scheduledFor"
LIMIT {limit}
"""


def _lit(value: str, type_name: str, dialect: str) -> str:
    """Prisma enum column value. Postgres needs an explicit cast, SQLite does not."""

    if dialect == "postgres":
        return f"CAST('{value}' AS \"{type_name}\")"
    return f"'{value}'"


@dataclass
class SqlFruitSource:
    """Prisma-shaped source. ``dialect`` is ``sqlite`` or ``postgres``."""

    dsn: str
    cadence: FruitCadence = field(default_factory=FruitCadence)
    dialect: str = "sqlite"
    auto_schema: bool = False
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        if self.dialect not in {"sqlite", "postgres"}:
            raise ValueError(f"unknown dialect {self.dialect!r}")
        self._p = "?" if self.dialect == "sqlite" else "%s"
        if self.dialect == "sqlite":
            directory = os.path.dirname(os.path.abspath(self.dsn))
            if directory:
                os.makedirs(directory, exist_ok=True)
            self._conn = sqlite3.connect(
                self.dsn, check_same_thread=False, isolation_level=None, timeout=10.0
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
        else:
            try:
                import psycopg  # type: ignore[import-not-found]
                from psycopg.rows import dict_row  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "postgres fruit backend requires the 'psycopg' extra"
                ) from exc
            self._conn = psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 - close must not raise on shutdown
            pass

    # -- helpers -----------------------------------------------------------

    def _fetch(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return list(cursor.fetchall())

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return int(cursor.rowcount or 0)

    def _begin(self) -> None:
        if self.dialect == "sqlite":
            self._conn.execute("BEGIN IMMEDIATE")

    def _commit(self) -> None:
        if self.dialect == "sqlite":
            self._conn.execute("COMMIT")

    def _rollback(self) -> None:
        if self.dialect == "sqlite":
            self._conn.execute("ROLLBACK")

    def _stamp(self, value: float) -> Any:
        moment = datetime.fromtimestamp(value, timezone.utc)
        return moment.isoformat() if self.dialect == "sqlite" else moment

    def _lock_clause(self, table_alias: str) -> str:
        if self.dialect == "postgres":
            return f"FOR UPDATE OF {table_alias} SKIP LOCKED"
        return ""

    def _enum(self, value: str, type_name: str) -> str:
        return _lit(value, type_name, self.dialect)

    # -- contract ----------------------------------------------------------

    def profile(self, camera_id: str) -> FruitProfile | None:
        rows = self._fetch(_PROFILE_QUERY.format(p=self._p), (camera_id,))
        return _profile_from_row(rows[0]) if rows else None

    def claim_due(self, now: float, limit: int) -> list[ClaimedRun]:
        claimed: list[ClaimedRun] = []
        with self._lock:
            try:
                self._begin()
                rows = self._fetch(
                    _CLAIM_DUE_SELECT.format(now=self._p, limit=int(limit))
                    + " "
                    + self._lock_clause("p"),
                    (self._stamp(now),),
                )
                for row in rows:
                    profile_rows = self._fetch(
                        _PROFILE_QUERY.format(p=self._p), (row["cameraId"],)
                    )
                    if not profile_rows:
                        continue
                    profile = _profile_from_row(profile_rows[0])
                    next_due = self.cadence.next_due(profile, now)
                    self._exec(
                        f'UPDATE "FruitCameraProfile" SET "nextDueAt" = {self._p},'
                        f' "lastScheduledAt" = {self._p}, "updatedAt" = {self._p}'
                        f' WHERE "cameraId" = {self._p}',
                        (
                            self._stamp(next_due),
                            self._stamp(now),
                            self._stamp(now),
                            row["cameraId"],
                        ),
                    )
                    run = self._insert_run(profile, now, RunTrigger.SCHEDULED)
                    claimed.append(ClaimedRun(run=run, profile=profile))
                self._commit()
            except Exception:
                self._rollback()
                raise
        return claimed

    def claim_manual(self, now: float, limit: int) -> list[ClaimedRun]:
        claimed: list[ClaimedRun] = []
        with self._lock:
            try:
                self._begin()
                rows = self._fetch(
                    _CLAIM_MANUAL_SELECT.format(
                        trigger=self._enum("MANUAL", "FruitSamplingTrigger"),
                        queued=self._enum("QUEUED", "FruitSamplingStatus"),
                        limit=int(limit),
                    )
                    + " "
                    + self._lock_clause("r")
                )
                for row in rows:
                    profile = self.profile(row["cameraId"])
                    if profile is None:
                        self._exec(
                            f'UPDATE "FruitSamplingRun" SET status = '
                            f'{self._enum("FAILED", "FruitSamplingStatus")},'
                            f' "finishedAt" = {self._p}, error = {self._p} WHERE id = {self._p}',
                            (
                                self._stamp(now),
                                "پروفایل نمونه‌برداری این دوربین تنظیم نشده است",
                                row["id"],
                            ),
                        )
                        continue
                    self._exec(
                        f'UPDATE "FruitSamplingRun" SET status = '
                        f'{self._enum("RUNNING", "FruitSamplingStatus")},'
                        f' "startedAt" = {self._p} WHERE id = {self._p}',
                        (self._stamp(now), row["id"]),
                    )
                    run = FruitRun(
                        run_id=row["id"],
                        camera_id=row["cameraId"],
                        trigger=RunTrigger.MANUAL,
                        status=RunStatus.RUNNING,
                        scheduled_for=_epoch(row["scheduledFor"]),
                        started_at=now,
                        count_interval_minutes=int(row["countIntervalMinutes"]),
                        quality_interval_minutes=profile.quality_interval_minutes,
                        quality_requested=bool(row["qualityRequested"]),
                    )
                    claimed.append(ClaimedRun(run=run, profile=profile))
                self._commit()
            except Exception:
                self._rollback()
                raise
        return claimed

    def mark_run_succeeded(self, run_id: str, now: float) -> None:
        with self._lock:
            self._exec(
                f'UPDATE "FruitSamplingRun" SET status = '
                f'{self._enum("SUCCEEDED", "FruitSamplingStatus")},'
                f' "finishedAt" = {self._p} WHERE id = {self._p}',
                (self._stamp(now), run_id),
            )

    def mark_run_failed(self, run_id: str, error: str, now: float) -> None:
        with self._lock:
            self._exec(
                f'UPDATE "FruitSamplingRun" SET status = '
                f'{self._enum("FAILED", "FruitSamplingStatus")},'
                f' "finishedAt" = {self._p}, error = {self._p} WHERE id = {self._p}',
                (self._stamp(now), error[:2000], run_id),
            )

    def mark_profile_success(self, camera_id: str, now: float) -> None:
        with self._lock:
            self._exec(
                f'UPDATE "FruitCameraProfile" SET "lastSuccessAt" = {self._p},'
                f' "consecutiveFailures" = 0, "lastError" = NULL'
                f' WHERE "cameraId" = {self._p}',
                (self._stamp(now), camera_id),
            )

    def mark_profile_failure(self, camera_id: str, error: str, now: float) -> None:
        with self._lock:
            self._exec(
                f'UPDATE "FruitCameraProfile" SET "lastFailureAt" = {self._p},'
                f' "lastError" = {self._p},'
                f' "consecutiveFailures" = "consecutiveFailures" + 1'
                f' WHERE "cameraId" = {self._p}',
                (self._stamp(now), error[:2000], camera_id),
            )

    # -- internals ---------------------------------------------------------

    def _insert_run(
        self, profile: FruitProfile, now: float, trigger: RunTrigger
    ) -> FruitRun:
        quality_requested = profile.quality_enabled and self.cadence.quality_due(
            now, profile.count_interval_minutes, profile.quality_interval_minutes
        )
        run_id = uuid4().hex
        self._exec(
            'INSERT INTO "FruitSamplingRun"'
            ' (id, "cameraId", trigger, status, "scheduledFor", "startedAt",'
            '  "countIntervalMinutes", "qualityRequested", "processedFrames",'
            '  "totalFruitObservations", "createdAt")'
            f" VALUES ({self._p}, {self._p},"
            f" {self._enum(trigger.value, 'FruitSamplingTrigger')},"
            f" {self._enum('RUNNING', 'FruitSamplingStatus')},"
            f" {self._p}, {self._p}, {self._p}, {self._p}, 0, 0, {self._p})",
            (
                run_id,
                profile.camera_id,
                self._stamp(now),
                self._stamp(now),
                profile.count_interval_minutes,
                quality_requested,
                self._stamp(now),
            ),
        )
        return FruitRun(
            run_id=run_id,
            camera_id=profile.camera_id,
            trigger=trigger,
            status=RunStatus.RUNNING,
            scheduled_for=now,
            started_at=now,
            count_interval_minutes=profile.count_interval_minutes,
            quality_interval_minutes=profile.quality_interval_minutes,
            quality_requested=quality_requested,
        )


def _profile_from_row(row: Any) -> FruitProfile:
    corners = row["corners"]
    if isinstance(corners, str):
        corners = json.loads(corners)
    points = tuple((float(point["x"]), float(point["y"])) for point in corners)
    stream_url = row["streamUrl"]
    if not stream_url:
        raise ValueError(f'camera {row["cameraId"]} has no streamUrl')
    return FruitProfile(
        camera_id=row["cameraId"],
        stream_url=stream_url,
        pallet_type=row["palletType"],
        corners=points,
        count_interval_minutes=int(row["countIntervalMinutes"]),
        quality_interval_minutes=int(row["qualityIntervalMinutes"]),
        quality_enabled=bool(row["qualityEnabled"]),
    )


def _epoch(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return datetime.fromisoformat(value).timestamp()
    if isinstance(value, datetime):
        return value.timestamp()
    raise TypeError(f"unsupported timestamp {value!r}")
