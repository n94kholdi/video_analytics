"""80-camera due test: spread across the jitter window, zero duplicate claims.

Usage:
    python scripts/load/scheduler_due_test.py --cameras 80 --interval 300

The test seeds every camera with the same due time, runs one scheduler pass,
and reports the start-time histogram and the claim ledger. A duplicate claim
would make ``duplicate_claims`` non-zero; it must stay 0.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.scheduler.cadence import JitterPolicy, spread_burst  # noqa: E402
from app.scheduler.lease import Job  # noqa: E402
from app.scheduler.service import Scheduler  # noqa: E402
from app.scheduler.settings import SchedulerSettings  # noqa: E402
from app.scheduler.store import SqlLeaseStore  # noqa: E402

BUCKET_SECONDS = 5.0


class LoggingStore:
    """Delegates to the durable store and records claim/lease events."""

    def __init__(self, inner, sink) -> None:
        self._inner = inner
        self._sink = sink

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def _emit(self, payload: dict) -> None:
        if self._sink is not None:
            self._sink.write(json.dumps(payload, sort_keys=True) + "\n")

    def claim(self, job_id, owner, now, lease_seconds):
        lease = self._inner.claim(job_id, owner, now, lease_seconds)
        self._emit(
            {
                "event": "claim" if lease is not None else "claim_refused",
                "job_id": job_id,
                "owner": owner,
                "token": lease.token if lease else None,
                "attempt": lease.attempt if lease else None,
                "lease_expires_at": lease.expires_at if lease else None,
            }
        )
        return lease

    def release(self, lease, *, next_due_at, now, outcome, attempts_delta=0):
        released = self._inner.release(
            lease,
            next_due_at=next_due_at,
            now=now,
            outcome=outcome,
            attempts_delta=attempts_delta,
        )
        self._emit(
            {
                "event": "release" if released else "release_refused",
                "job_id": lease.job.job_id,
                "owner": lease.owner,
                "token": lease.token,
                "outcome": outcome,
                "next_due_at": next_due_at,
            }
        )
        return released

    def reclaim_expired(self, now, *, next_due_at=None):
        reclaimed = self._inner.reclaim_expired(now, next_due_at=next_due_at)
        for job in reclaimed:
            self._emit(
                {
                    "event": "reclaim",
                    "job_id": job.job_id,
                    "previous_owner": None,
                    "next_due_at": job.next_due_at,
                }
            )
        return reclaimed


def run(cameras: int, interval: float, window: float, max_in_flight: int, log_path=None) -> dict:
    now = time.time()
    path = pathlib.Path(tempfile.mkdtemp(prefix="scheduler-due-")) / "scheduler.sqlite3"
    store = SqlLeaseStore(str(path), auto_schema=True)
    sink = open(log_path, "w", encoding="utf-8") if log_path else None
    observed = LoggingStore(store, sink)
    policy = JitterPolicy(window_seconds=window, ratio=0.1)
    plan = spread_burst(
        (f"cam-{index:03d}" for index in range(cameras)),
        now,
        interval_seconds=interval,
        policy=policy,
    )
    for camera_id, due in plan.items():
        store.upsert_job(
            Job(
                job_id=camera_id,
                pool="fruit",
                interval_seconds=interval,
                next_due_at=due,
                payload={"camera_id": camera_id},
            )
        )

    executed: list[tuple[str, float]] = []
    settings = SchedulerSettings(
        enabled=True,
        backend="sqlite",
        owner_id="due-test",
        lease_seconds=30.0,
        heartbeat_seconds=10.0,
        jitter_window_seconds=window,
        jitter_ratio=0.1,
        max_in_flight=max_in_flight,
        max_claims_per_tick=cameras * 2,
    )
    scheduler = Scheduler(
        observed,
        settings,
        lambda job: executed.append((job.job_id, time.time())),
        clock=time.time,
    )

    claims = 0
    rounds = 0
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        report = scheduler.tick()
        claims += len(report.claimed)
        rounds += 1
        scheduler.wait_idle(30)
        if len({camera_id for camera_id, _ in executed}) >= cameras:
            break
        if not report.claimed:
            time.sleep(0.1)

    offsets = [started - now for _, started in executed]
    buckets = Counter(int(offset // BUCKET_SECONDS) for offset in offsets)
    unique = {camera_id for camera_id, _ in executed}
    if sink is not None:
        sink.close()
    store.close()

    return {
        "cameras": cameras,
        "interval_seconds": interval,
        "jitter_window_seconds": window,
        "start_spread_seconds": round(max(offsets) - min(offsets), 3) if offsets else 0.0,
        "start_min_seconds": round(min(offsets), 3) if offsets else None,
        "start_max_seconds": round(max(offsets), 3) if offsets else None,
        "histogram_bucket_seconds": BUCKET_SECONDS,
        "histogram": {f"{int(bucket * BUCKET_SECONDS)}s": count for bucket, count in sorted(buckets.items())},
        "claimed_total": claims,
        "unique_executed": len(unique),
        "executed_total": len(executed),
        "duplicate_claims": claims - len(unique),
        "duplicate_executions": len(executed) - len(unique),
        "max_in_flight": max_in_flight,
        "rounds": rounds,
        "scheduler_metrics": scheduler.status()["metrics"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, default=80)
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument("--window", type=float, default=60.0, dest="window")
    parser.add_argument("--max-in-flight", type=int, default=8)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--log-out", type=str, default=None, dest="log_out")
    args = parser.parse_args()

    result = run(
        args.cameras,
        args.interval,
        args.window,
        args.max_in_flight,
        log_path=args.log_out,
    )
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(payload + "\n", encoding="utf-8")

    ok = (
        result["duplicate_claims"] == 0
        and result["unique_executed"] == args.cameras
        and result["start_spread_seconds"] >= args.window * 0.5
    )
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
