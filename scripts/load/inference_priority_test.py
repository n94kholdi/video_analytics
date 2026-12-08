#!/usr/bin/env python3
"""Prove incident priority and reservation under fruit load (S6).

Submits a fruit stream while incident jobs arrive on a fixed cadence and reports
incident queue wait p50/p95/p99 against the SLO. Model latency is simulated by
the fake adapter; this measures the dispatcher and reservation policy, not GPU
speed.

Usage:
    python scripts/load/inference_priority_test.py --fruit-jobs 100 --incident-jobs 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference.backend import LocalBackend
from app.inference.testing import FakeAdapter, FakeVram, inference_config


def percentile(samples: list[float], fraction: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fruit-jobs", type=int, default=100)
    parser.add_argument("--incident-jobs", type=int, default=20)
    parser.add_argument("--fruit-ms", type=float, default=20.0)
    parser.add_argument("--incident-ms", type=float, default=10.0)
    parser.add_argument("--fruit-threads", type=int, default=2)
    parser.add_argument("--slo-ms", type=float, default=5000.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.fruit_jobs < 1 or args.incident_jobs < 1:
        parser.error("job counts must be >= 1")

    config = inference_config(INFERENCE_ROLE="vlm")
    vram = FakeVram()
    adapter = FakeAdapter(task="vlm", duration_ms=0, vram=vram)
    backend = LocalBackend(config, {"vlm": adapter})

    # Per-op latency without a second adapter: wrap execute with a sleep.
    original = adapter.execute
    latencies = {"vlm_fruit": args.fruit_ms, "vlm_incident": args.incident_ms}

    def timed_execute(op, payload):
        time.sleep(latencies.get(str(payload.get("lane") or "vlm_incident"), 0.0) / 1000.0)
        return original(op, payload)

    adapter.execute = timed_execute  # type: ignore[method-assign]

    errors: list[str] = []
    lock = threading.Lock()

    def fruit_worker(count: int) -> None:
        for _ in range(count):
            try:
                backend.submit("vlm_fruit", "interpret", {"lane": "vlm_fruit"})
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(f"fruit: {exc}")

    backend.start()
    started = time.perf_counter()
    threads = [
        threading.Thread(target=fruit_worker, args=(args.fruit_jobs // args.fruit_threads,))
        for _ in range(args.fruit_threads)
    ]
    for thread in threads:
        thread.start()
    time.sleep(0.02)
    incident_latencies: list[float] = []
    try:
        for _ in range(args.incident_jobs):
            sent = time.perf_counter()
            backend.submit("vlm_incident", "interpret", {"lane": "vlm_incident"})
            incident_latencies.append(round((time.perf_counter() - sent) * 1000.0, 2))
            time.sleep(0.01)
    finally:
        for thread in threads:
            thread.join()
        status = backend.service.status()
        backend.stop()
    elapsed = time.perf_counter() - started

    gate = status["gates"]["vlm"]
    waits = status["task_waits"]["vlm_incident"]
    summary = {
        "fruit_jobs": args.fruit_jobs,
        "incident_jobs": args.incident_jobs,
        "fruit_ms": args.fruit_ms,
        "incident_ms": args.incident_ms,
        "elapsed_s": round(elapsed, 2),
        "incident_end_to_end_ms": {
            "p50": percentile(incident_latencies, 0.50),
            "p95": percentile(incident_latencies, 0.95),
            "p99": percentile(incident_latencies, 0.99),
            "max": max(incident_latencies) if incident_latencies else None,
        },
        "incident_queue_wait_ms": waits,
        "gate": {
            "max_concurrency": gate["max_concurrency"],
            "reserved_incident_lane": config.models["vlm_fruit"].reserved_slots,
            "peak_inflight": gate["peak_inflight"],
            "peak_depth": gate["peak_depth"],
            "admitted": gate["admitted"],
            "rejected_queue_full": gate["rejected_queue_full"],
            "expired_in_queue": gate["expired_in_queue"],
            "max_batch_seen": gate["max_batch_seen"],
        },
        "slo_ms": args.slo_ms,
        "errors": errors,
    }
    p95 = summary["incident_end_to_end_ms"]["p95"] or 0.0
    summary["passed"] = bool(p95 and p95 <= args.slo_ms and not errors)
    print(json.dumps(summary, indent=2, default=str))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
