-- S3 scheduler lease tables (additive, idempotent).
--
-- Owner: video_analytics scheduler service.
-- Target database: the analytics database (ANALYTICS_DATABASE_URL).
-- This is NOT a Prisma migration and it does not alter any existing table.
--
-- Apply only after the plan in docs/architecture/adr/ADR-003-scheduler.md is
-- approved. Setting VIDEO_ANALYTICS_SCHEDULER_AUTO_SCHEMA=true applies the
-- same DDL at process start for local and staging use.

CREATE TABLE IF NOT EXISTS scheduler_job (
    job_id TEXT PRIMARY KEY,
    pool TEXT NOT NULL,
    interval_seconds DOUBLE PRECISION NOT NULL,
    next_due_at DOUBLE PRECISION NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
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

CREATE INDEX IF NOT EXISTS scheduler_job_due_idx
    ON scheduler_job (enabled, next_due_at, lease_expires_at);

-- Rollback: the scheduler has no foreign keys into product tables, so dropping
-- the table restores the previous state. Keep a copy for audit if leases are
-- still active:
--   CREATE TABLE scheduler_job_backup AS SELECT * FROM scheduler_job;
--   DROP TABLE scheduler_job;
