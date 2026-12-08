"""Stage trace and processed-frame storage.

Two rules from the S5 gate are enforced here, not in a model client:

1. Every run has one row per stage (``count``, ``quality``) with its own status,
   attempt, artifact reference, and prediction. Quality and counting are
   therefore traceable separately.
2. Only a processed frame is stored. ``save`` rejects an empty image and a
   skipped frame never reaches this module at all; ``note_skipped`` increments a
   counter and writes nothing.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from app.fruit.model import (
    FruitStage,
    ProcessedArtifact,
    StageRecord,
    StageStatus,
)

_STAGE_DDL = """
CREATE TABLE IF NOT EXISTS fruit_run_stage (
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    started_at REAL NOT NULL,
    heartbeat_at REAL NOT NULL,
    finished_at REAL,
    prediction TEXT,
    artifact_ref TEXT,
    error TEXT,
    PRIMARY KEY (run_id, stage)
)
"""


@runtime_checkable
class StageStore(Protocol):
    """Durable per-stage fact, independent of the web process."""

    def start(
        self, run_id: str, stage: FruitStage, now: float, attempt: int
    ) -> StageRecord: ...

    def heartbeat(self, run_id: str, stage: FruitStage, now: float) -> None: ...

    def finish(
        self,
        run_id: str,
        stage: FruitStage,
        status: StageStatus,
        now: float,
        *,
        prediction: Mapping[str, Any] | None = None,
        artifact_ref: str | None = None,
        error: str | None = None,
    ) -> bool:
        """Close the stage. Returns False when it was already closed (timeout)."""
        ...

    def get(self, run_id: str, stage: FruitStage) -> StageRecord | None: ...

    def list_for_run(self, run_id: str) -> list[StageRecord]: ...

    def stale(self, now: float, older_than_seconds: float) -> list[StageRecord]: ...


class InMemoryStageStore:
    """Twin used by tests and the load test. Thread-safe."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, FruitStage], StageRecord] = {}
        self._lock = threading.RLock()

    def start(
        self, run_id: str, stage: FruitStage, now: float, attempt: int
    ) -> StageRecord:
        record = StageRecord(
            run_id=run_id,
            stage=stage,
            status=StageStatus.RUNNING,
            attempt=attempt,
            started_at=now,
            heartbeat_at=now,
        )
        with self._lock:
            self._rows[(run_id, stage)] = record
        return record

    def heartbeat(self, run_id: str, stage: FruitStage, now: float) -> None:
        with self._lock:
            record = self._rows.get((run_id, stage))
            if record is not None:
                self._rows[(run_id, stage)] = StageRecord(
                    run_id=record.run_id,
                    stage=record.stage,
                    status=record.status,
                    attempt=record.attempt,
                    started_at=record.started_at,
                    heartbeat_at=now,
                    finished_at=record.finished_at,
                    prediction=record.prediction,
                    artifact_ref=record.artifact_ref,
                    error=record.error,
                )

    def finish(
        self,
        run_id: str,
        stage: FruitStage,
        status: StageStatus,
        now: float,
        *,
        prediction: Mapping[str, Any] | None = None,
        artifact_ref: str | None = None,
        error: str | None = None,
    ) -> bool:
        with self._lock:
            record = self._rows.get((run_id, stage))
            if record is None:
                raise KeyError(f"stage {stage.value} of run {run_id} was never started")
            if record.status is not StageStatus.RUNNING:
                return False
            self._rows[(run_id, stage)] = StageRecord(
                run_id=record.run_id,
                stage=record.stage,
                status=status,
                attempt=record.attempt,
                started_at=record.started_at,
                heartbeat_at=now,
                finished_at=now,
                prediction=prediction,
                artifact_ref=artifact_ref,
                error=error,
            )
            return True

    def get(self, run_id: str, stage: FruitStage) -> StageRecord | None:
        with self._lock:
            return self._rows.get((run_id, stage))

    def list_for_run(self, run_id: str) -> list[StageRecord]:
        with self._lock:
            return sorted(
                (record for (rid, _), record in self._rows.items() if rid == run_id),
                key=lambda record: record.started_at,
            )

    def stale(self, now: float, older_than_seconds: float) -> list[StageRecord]:
        cutoff = now - older_than_seconds
        with self._lock:
            return [
                record
                for record in self._rows.values()
                if record.status is StageStatus.RUNNING and record.heartbeat_at < cutoff
            ]


@dataclass
class SqlStageStore:
    """Stage facts in the analytics database. Additive, no Prisma change."""

    dsn: str
    dialect: str = "sqlite"
    auto_schema: bool = True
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
        else:
            try:
                import psycopg  # type: ignore[import-not-found]
                from psycopg.rows import dict_row  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "postgres fruit backend requires the 'psycopg' extra"
                ) from exc
            self._conn = psycopg.connect(self.dsn, autocommit=True, row_factory=dict_row)
        if self.auto_schema:
            self.apply_schema()

    def apply_schema(self) -> None:
        with self._lock:
            if self.dialect == "sqlite":
                self._conn.executescript(_STAGE_DDL)
                return
            self._conn.cursor().execute(_STAGE_DDL)

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001 - close must not raise on shutdown
            pass

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return int(cursor.rowcount or 0)

    def _fetch(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        cursor = self._conn.cursor()
        cursor.execute(sql, params)
        return list(cursor.fetchall())

    def start(
        self, run_id: str, stage: FruitStage, now: float, attempt: int
    ) -> StageRecord:
        with self._lock:
            self._exec(
                "INSERT INTO fruit_run_stage"
                " (run_id, stage, status, attempt, started_at, heartbeat_at)"
                f" VALUES ({self._p}, {self._p}, {self._p}, {self._p}, {self._p}, {self._p})"
                " ON CONFLICT (run_id, stage) DO UPDATE SET status = excluded.status,"
                " attempt = excluded.attempt, started_at = excluded.started_at,"
                " heartbeat_at = excluded.heartbeat_at, finished_at = NULL,"
                " prediction = NULL, artifact_ref = NULL, error = NULL",
                (run_id, stage.value, StageStatus.RUNNING.value, attempt, now, now),
            )
        return StageRecord(
            run_id=run_id,
            stage=stage,
            status=StageStatus.RUNNING,
            attempt=attempt,
            started_at=now,
            heartbeat_at=now,
        )

    def heartbeat(self, run_id: str, stage: FruitStage, now: float) -> None:
        with self._lock:
            self._exec(
                "UPDATE fruit_run_stage SET heartbeat_at = "
                f"{self._p} WHERE run_id = {self._p} AND stage = {self._p}",
                (now, run_id, stage.value),
            )

    def finish(
        self,
        run_id: str,
        stage: FruitStage,
        status: StageStatus,
        now: float,
        *,
        prediction: Mapping[str, Any] | None = None,
        artifact_ref: str | None = None,
        error: str | None = None,
    ) -> bool:
        body = json.dumps(dict(prediction), ensure_ascii=False) if prediction else None
        with self._lock:
            changed = self._exec(
                "UPDATE fruit_run_stage SET status = "
                f"{self._p}, heartbeat_at = {self._p}, finished_at = {self._p},"
                f" prediction = {self._p}, artifact_ref = {self._p}, error = {self._p}"
                f" WHERE run_id = {self._p} AND stage = {self._p} AND status = {self._p}",
                (
                    status.value,
                    now,
                    now,
                    body,
                    artifact_ref,
                    error,
                    run_id,
                    stage.value,
                    StageStatus.RUNNING.value,
                ),
            )
            return changed > 0

    def get(self, run_id: str, stage: FruitStage) -> StageRecord | None:
        with self._lock:
            rows = self._fetch(
                "SELECT * FROM fruit_run_stage WHERE run_id = "
                f"{self._p} AND stage = {self._p}",
                (run_id, stage.value),
            )
        return _record_from_row(rows[0]) if rows else None

    def list_for_run(self, run_id: str) -> list[StageRecord]:
        with self._lock:
            rows = self._fetch(
                f"SELECT * FROM fruit_run_stage WHERE run_id = {self._p}"
                " ORDER BY started_at",
                (run_id,),
            )
        return [_record_from_row(row) for row in rows]

    def stale(self, now: float, older_than_seconds: float) -> list[StageRecord]:
        cutoff = now - older_than_seconds
        with self._lock:
            rows = self._fetch(
                "SELECT * FROM fruit_run_stage WHERE status = "
                f"{self._p} AND heartbeat_at < {self._p}",
                (StageStatus.RUNNING.value, cutoff),
            )
        return [_record_from_row(row) for row in rows]


def _record_from_row(row: Any) -> StageRecord:
    prediction = row["prediction"]
    if isinstance(prediction, str):
        prediction = json.loads(prediction) if prediction else None
    return StageRecord(
        run_id=row["run_id"],
        stage=FruitStage(row["stage"]),
        status=StageStatus(row["status"]),
        attempt=int(row["attempt"]),
        started_at=float(row["started_at"]),
        heartbeat_at=float(row["heartbeat_at"]),
        finished_at=float(row["finished_at"]) if row["finished_at"] is not None else None,
        prediction=prediction,
        artifact_ref=row["artifact_ref"],
        error=row["error"],
    )


# ---------------------------------------------------------------------------
# Artifact storage
# ---------------------------------------------------------------------------


@runtime_checkable
class ArtifactStore(Protocol):
    def save(self, artifact: ProcessedArtifact) -> str: ...

    def note_skipped(self, run_id: str, stage: FruitStage, reason: str) -> None: ...

    def refs(self, run_id: str) -> list[str]: ...


class InMemoryArtifactStore:
    """Twin for tests: one artifact per (run, stage), skipped is a counter."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, FruitStage], ProcessedArtifact] = {}
        self.skipped: list[tuple[str, FruitStage, str]] = []
        self._lock = threading.RLock()

    def save(self, artifact: ProcessedArtifact) -> str:
        if not artifact.image:
            raise ValueError("artifact_rejected: no processed frame bytes")
        ref = f"memory://{artifact.run_id}/{artifact.stage.value}"
        with self._lock:
            self._items[(artifact.run_id, artifact.stage)] = artifact
        return ref

    def note_skipped(self, run_id: str, stage: FruitStage, reason: str) -> None:
        with self._lock:
            self.skipped.append((run_id, stage, reason))

    def refs(self, run_id: str) -> list[str]:
        with self._lock:
            return [
                f"memory://{run_id}/{stage.value}"
                for (rid, stage) in self._items
                if rid == run_id
            ]

    def artifact(self, run_id: str, stage: FruitStage) -> ProcessedArtifact | None:
        return self._items.get((run_id, stage))

    def count(self) -> int:
        return len(self._items)


@dataclass
class ProcessedFrameStore:
    """Writes exactly one processed PNG per run and stage under ``root``."""

    root: str
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def save(self, artifact: ProcessedArtifact) -> str:
        if not artifact.image:
            raise ValueError("artifact_rejected: no processed frame bytes")
        directory = os.path.join(self.root, artifact.run_id)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{artifact.stage.value}.png")
        with self._lock:
            with open(path, "wb") as handle:
                handle.write(artifact.image)
            with open(os.path.join(directory, f"{artifact.stage.value}.json"), "w", encoding="utf-8") as handle:
                json.dump(dict(artifact.prediction), handle, ensure_ascii=False)
        return path

    def note_skipped(self, run_id: str, stage: FruitStage, reason: str) -> None:
        """A skipped frame is never written. The counter lives in ``FruitMetrics``."""

    def refs(self, run_id: str) -> list[str]:
        directory = os.path.join(self.root, run_id)
        if not os.path.isdir(directory):
            return []
        return sorted(
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(".png")
        )
