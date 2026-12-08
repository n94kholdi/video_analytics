"""SQL source against the real Prisma table shape (SQLite twin of Postgres)."""

from __future__ import annotations

import sqlite3

import pytest

from app.fruit.cadence import FruitCadence
from app.fruit.model import RunStatus, RunTrigger
from app.fruit.source import SqlFruitSource

DDL = """
CREATE TABLE "Camera" (
    id TEXT PRIMARY KEY,
    "streamUrl" TEXT,
    "deletedAt" TEXT
);
CREATE TABLE "FruitCameraProfile" (
    id TEXT PRIMARY KEY,
    "cameraId" TEXT NOT NULL UNIQUE,
    enabled INTEGER NOT NULL DEFAULT 0,
    "palletType" TEXT NOT NULL DEFAULT 'standard_large',
    corners TEXT NOT NULL,
    "countIntervalMinutes" INTEGER NOT NULL DEFAULT 30,
    "qualityIntervalMinutes" INTEGER NOT NULL DEFAULT 60,
    "qualityEnabled" INTEGER NOT NULL DEFAULT 1,
    "nextDueAt" TEXT,
    "lastScheduledAt" TEXT,
    "lastSuccessAt" TEXT,
    "lastFailureAt" TEXT,
    "consecutiveFailures" INTEGER NOT NULL DEFAULT 0,
    "lastError" TEXT,
    "createdAt" TEXT NOT NULL,
    "updatedAt" TEXT NOT NULL
);
CREATE TABLE "FruitSamplingRun" (
    id TEXT PRIMARY KEY,
    "cameraId" TEXT NOT NULL,
    trigger TEXT NOT NULL DEFAULT 'SCHEDULED',
    status TEXT NOT NULL DEFAULT 'QUEUED',
    "scheduledFor" TEXT NOT NULL,
    "startedAt" TEXT,
    "finishedAt" TEXT,
    "countIntervalMinutes" INTEGER NOT NULL,
    "qualityRequested" INTEGER NOT NULL DEFAULT 0,
    "processedFrames" INTEGER NOT NULL DEFAULT 0,
    "totalFruitObservations" INTEGER NOT NULL DEFAULT 0,
    "sizeStatistics" TEXT,
    "previewUrl" TEXT,
    "measurementRunId" TEXT,
    "qualityAssessmentId" TEXT,
    error TEXT,
    "createdAt" TEXT NOT NULL
);
"""

CORNERS = '[{"x":0.1,"y":0.1},{"x":0.9,"y":0.1},{"x":0.9,"y":0.9},{"x":0.1,"y":0.9}]'


@pytest.fixture()
def dsn(tmp_path):
    path = tmp_path / "prisma.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(DDL)
    for index in range(3):
        camera = f"cam-{index}"
        connection.execute(
            'INSERT INTO "Camera" (id, "streamUrl", "deletedAt") VALUES (?, ?, NULL)',
            (camera, f"rtsp://example/{camera}"),
        )
        connection.execute(
            'INSERT INTO "FruitCameraProfile"'
            ' (id, "cameraId", enabled, corners, "nextDueAt", "createdAt", "updatedAt")'
            " VALUES (?, ?, 1, ?, ?, ?, ?)",
            (
                f"profile-{index}",
                camera,
                CORNERS,
                "2025-10-01T00:00:00+00:00",
                "2025-10-01T00:00:00+00:00",
                "2025-10-01T00:00:00+00:00",
            ),
        )
    connection.commit()
    connection.close()
    return str(path)


def _now() -> float:
    from datetime import datetime, timezone

    return datetime(2025, 10, 1, tzinfo=timezone.utc).timestamp() + 60.0


def test_claim_due_advances_next_due_and_creates_a_running_row(dsn) -> None:
    source = SqlFruitSource(dsn, cadence=FruitCadence(), dialect="sqlite")
    try:
        now = _now()
        first = source.claim_due(now, limit=2)
        assert len(first) == 2
        assert all(item.run.trigger is RunTrigger.SCHEDULED for item in first)
        assert all(item.run.status is RunStatus.RUNNING for item in first)

        # The same instant must not claim the same camera again.
        second = source.claim_due(now, limit=2)
        assert {item.profile.camera_id for item in first}.isdisjoint(
            {item.profile.camera_id for item in second}
        )

        profile = source.profile("cam-0")
        assert profile is not None
        assert profile.count_interval_minutes == 30
        assert len(profile.corners) == 4
    finally:
        source.close()


def test_claim_manual_moves_queued_to_running(dsn) -> None:
    connection = sqlite3.connect(dsn)
    connection.execute(
        'INSERT INTO "FruitSamplingRun"'
        ' (id, "cameraId", trigger, status, "scheduledFor", "countIntervalMinutes",'
        '  "qualityRequested", "createdAt")'
        " VALUES ('run-manual', 'cam-0', 'MANUAL', 'QUEUED', ?, 30, 1, ?)",
        ("2025-10-01T00:01:00+00:00", "2025-10-01T00:01:00+00:00"),
    )
    connection.commit()
    connection.close()

    source = SqlFruitSource(dsn, cadence=FruitCadence(), dialect="sqlite")
    try:
        claimed = source.claim_manual(_now(), limit=1)
        assert len(claimed) == 1
        assert claimed[0].run.run_id == "run-manual"
        assert claimed[0].run.trigger is RunTrigger.MANUAL
        assert source.claim_manual(_now(), limit=1) == []
    finally:
        source.close()


def test_mark_run_failed_and_profile_health(dsn) -> None:
    source = SqlFruitSource(dsn, cadence=FruitCadence(), dialect="sqlite")
    try:
        claimed = source.claim_due(_now(), limit=1)[0]
        source.mark_run_failed(claimed.run.run_id, "timeout", _now())
        source.mark_profile_failure(claimed.profile.camera_id, "timeout", _now())

        connection = sqlite3.connect(dsn)
        status = connection.execute(
            'SELECT status, error FROM "FruitSamplingRun" WHERE id = ?',
            (claimed.run.run_id,),
        ).fetchone()
        health = connection.execute(
            'SELECT "consecutiveFailures", "lastError" FROM "FruitCameraProfile"'
            ' WHERE "cameraId" = ?',
            (claimed.profile.camera_id,),
        ).fetchone()
        connection.close()
        assert status == ("FAILED", "timeout")
        assert health == (1, "timeout")
    finally:
        source.close()
