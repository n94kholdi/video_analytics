"""Scheduler crash test: kill the owner mid-claim, prove no job is lost.

Usage:
    python scripts/load/scheduler_crash_test.py --kill-after 5 --cameras 80

The parent seeds a durable job set, starts a child that claims N jobs and then
exits hard (``os._exit``, no cleanup, no release, no heartbeat). After the
lease expires the parent runs a recovery scheduler on the same database and
checks that every seeded job ran exactly once across the whole run.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.scheduler.lease import Job  # noqa: E402
from app.scheduler.service import Scheduler  # noqa: E402
from app.scheduler.settings import SchedulerSettings  # noqa: E402
from app.scheduler.store import SqlLeaseStore  # noqa: E402


def _settings(owner: str, lease: float, max_in_flight: int) -> SchedulerSettings:
    return SchedulerSettings(
        enabled=True,
        backend="sqlite",
        owner_id=owner,
        lease_seconds=lease,
        heartbeat_seconds=max(1.0, lease / 3.0),
        jitter_window_seconds=60.0,
        jitter_ratio=0.1,
        max_in_flight=max_in_flight,
        max_claims_per_tick=1000,
    )


def _seed(path: str, cameras: int, now: float) -> None:
    store = SqlLeaseStore(path, auto_schema=True)
    for index in range(cameras):
        camera_id = f"cam-{index:03d}"
        store.upsert_job(
            Job(
                job_id=camera_id,
                pool="fruit",
                interval_seconds=300,
                next_due_at=now,
                payload={"camera_id": camera_id},
            )
        )
    store.close()


def _child(path: str, kill_after: int, lease: float) -> int:
    """Claim work, then die without releasing or finishing."""

    store = SqlLeaseStore(path)
    claimed = 0
    for job in store.due_jobs(time.time(), limit=kill_after):
        if store.claim(job.job_id, "owner-crashed", time.time(), lease) is not None:
            claimed += 1
    print(json.dumps({"child_claimed": claimed}))
    sys.stdout.flush()
    # Hard exit: no release, no heartbeat, no exception handling.
    import os

    os._exit(9)


def run(cameras: int, kill_after: int, lease: float, max_in_flight: int) -> dict:
    path = str(pathlib.Path(tempfile.mkdtemp(prefix="scheduler-crash-")) / "scheduler.sqlite3")
    started_at = time.time()
    _seed(path, cameras, started_at)

    child = subprocess.run(
        [sys.executable, __file__, "--child", "--path", path,
         "--kill-after", str(kill_after), "--lease", str(lease)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    child_claimed = 0
    for line in child.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            child_claimed = int(json.loads(line).get("child_claimed", 0))

    time.sleep(lease + 1.0)

    store = SqlLeaseStore(path)
    executed: list[str] = []
    recovered = Scheduler(
        store,
        _settings("owner-recovered", lease, max_in_flight),
        lambda job: executed.append(job.job_id),
        clock=time.time,
    )
    reclaimed = 0
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        report = recovered.tick()
        reclaimed += len(report.reclaimed)
        recovered.wait_idle(30)
        if len(set(executed)) >= cameras:
            break
        if not report.claimed:
            time.sleep(0.1)

    unique = set(executed)
    store.close()
    snapshot = recovered.metrics.snapshot()
    return {
        "cameras": cameras,
        "kill_after": kill_after,
        "lease_seconds": lease,
        "child_exit_code": child.returncode,
        "child_claimed": child_claimed,
        "reclaimed_leases": reclaimed,
        "executed_total": len(executed),
        "unique_executed": len(unique),
        "lost_jobs": cameras - len(unique),
        "duplicate_executions": len(executed) - len(unique),
        "rejected": dict(snapshot.rejected_total),
        "elapsed_seconds": round(time.time() - started_at, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, default=80)
    parser.add_argument("--kill-after", type=int, default=5)
    parser.add_argument("--lease", type=float, default=5.0)
    parser.add_argument("--max-in-flight", type=int, default=8)
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--path", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        if not args.path:
            raise SystemExit("--child requires --path")
        return _child(args.path, args.kill_after, args.lease)

    result = run(args.cameras, args.kill_after, args.lease, args.max_in_flight)
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(payload + "\n", encoding="utf-8")

    ok = (
        result["lost_jobs"] == 0
        and result["unique_executed"] == args.cameras
        and result["child_exit_code"] != 0
        and result["reclaimed_leases"] >= 1
    )
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
