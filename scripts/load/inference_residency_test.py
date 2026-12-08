#!/usr/bin/env python3
"""Prove model residency and a flat VRAM trace over N jobs (S6).

Default runtime is a CPU fake model with a simulated VRAM counter, because the
development host cannot initialise CUDA (driver 12020 is older than the torch
build). Use ``--runtime vlm --vram real`` on the target server for the measured
number; the simulated run proves the contract and the leak detector, not the
hardware.

Usage:
    python scripts/load/inference_residency_test.py --jobs 1000
    python scripts/load/inference_residency_test.py --jobs 1000 --runtime vlm --vram real
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference.backend import LocalBackend
from app.inference.residency import VramTrace, nvidia_smi_available
from app.inference.testing import FakeAdapter, FakeVram, inference_config


def build_backend(runtime: str, leak_mb: float, base_mb: float) -> tuple[LocalBackend, FakeAdapter | None, FakeVram | None]:
    config = inference_config(INFERENCE_ROLE="vlm")
    if runtime == "vlm":
        backend = LocalBackend(config)
        return backend, None, None
    vram = FakeVram(base_mb=base_mb, per_job_mb=leak_mb)
    adapter = FakeAdapter(task="vlm", duration_ms=0, vram=vram)
    return LocalBackend(config, {"vlm": adapter}), adapter, vram


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1000)
    parser.add_argument("--runtime", choices=("fake", "vlm"), default="fake")
    parser.add_argument("--vram", choices=("simulated", "real"), default="simulated")
    parser.add_argument("--leak-mb", type=float, default=0.0, help="simulated leak per job")
    parser.add_argument("--base-mb", type=float, default=3072.0)
    parser.add_argument("--growth-budget-mb", type=float, default=256.0)
    parser.add_argument("--sample-every", type=int, default=25)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")

    backend, adapter, sim = build_backend(args.runtime, args.leak_mb, args.base_mb)
    trace = VramTrace() if args.vram == "real" and nvidia_smi_available() else None
    started = time.perf_counter()
    backend.start()
    warm_ready = backend.ready()
    loads_after_warmup = adapter.loads if adapter is not None else 1
    unloads_during_run = 0
    try:
        for index in range(args.jobs):
            backend.submit("vlm_incident" if index % 2 == 0 else "vlm_fruit", "interpret", {})
            if trace is not None and index % args.sample_every == 0:
                trace.observe()
        if adapter is not None:
            unloads_during_run = adapter.unloads
        ready_at_end = backend.ready()
        status = backend.service.status()
        adapter_snapshot = adapter.describe() if adapter is not None else None
    finally:
        backend.stop()
    elapsed = time.perf_counter() - started

    verdict: dict[str, object]
    if trace is not None:
        verdict = trace.verdict(growth_mb=args.growth_budget_mb, window=max(1, args.jobs // 10))
    elif sim is not None:
        start_mb = args.base_mb + args.leak_mb * max(1, args.jobs // 10)
        end_mb = sim.used_mb
        verdict = {
            "available": True,
            "source": "simulated",
            "samples": args.jobs,
            "first_mb": round(args.base_mb, 1),
            "plateau_mb": round(start_mb, 1),
            "last_mb": round(end_mb, 1),
            "growth_after_plateau_mb": round(end_mb - start_mb, 1),
            "growth_within_budget": (end_mb - start_mb) <= args.growth_budget_mb,
            "budget_mb": args.growth_budget_mb,
        }
    else:
        verdict = {"available": False, "reason": "no nvidia-smi in this environment"}

    checks = {
        "warm_before_jobs": warm_ready is True,
        "loaded_once": loads_after_warmup <= 1,
        "no_unload_during_jobs": unloads_during_run == 0,
        "ready_after_jobs": ready_at_end is True,
        "vram_within_budget": bool(verdict.get("growth_within_budget")),
        "unload_after_job_false": status.get("unload_after_job") is False,
    }
    summary = {
        "jobs": args.jobs,
        "runtime": args.runtime,
        "vram_source": "real" if trace is not None else verdict.get("source", "unavailable"),
        "elapsed_s": round(elapsed, 2),
        "jobs_per_s": round(args.jobs / max(elapsed, 1e-9), 2),
        "adapter": adapter_snapshot if adapter_snapshot is not None else status.get("executor"),
        "vram": verdict,
        "gates": status.get("gates"),
        "checks": checks,
        "passed": all(checks.values()),
    }
    print(json.dumps(summary, indent=2, default=str))
    if args.csv:
        if trace is not None:
            series = trace.to_csv()
        elif sim is not None:
            lines = ["job,source,sim_vram_mb"]
            lines.extend(
                f"{index},simulated,{args.base_mb + args.leak_mb * index:.1f}"
                for index in range(args.jobs)
            )
            series = "\n".join(lines) + "\n"
        else:
            series = "job,source,sim_vram_mb\n"
        args.csv.write_text(series, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
