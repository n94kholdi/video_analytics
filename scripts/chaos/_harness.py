"""Shared S8 chaos harness.

Each chaos script runs in-process, writes one JSON evidence file under
``docs/architecture/evidence/S8``, and exits non-zero when its gate fails. No
Docker, no GPU, and no live RTSP are required; the failures are real code paths
with fakes only at the I/O boundary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PLATFORM = ROOT.parent
EVIDENCE = PLATFORM / "docs" / "architecture" / "evidence" / "S8"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.observability.dlq import DlqService, JsonlDlqStore  # noqa: E402
from app.observability.gpu import GpuProbe, GpuReading  # noqa: E402
from app.observability.prometheus import parse, scalar, validate  # noqa: E402
from app.observability.registry import MetricsRegistry  # noqa: E402
from app.observability.runtime import ObservabilityRuntime  # noqa: E402
from app.observability.slo import AlertEvaluator  # noqa: E402
from app.storage.policy import StorageCounters, StoragePolicy  # noqa: E402


def workspace(name: str) -> Path:
    base = Path(tempfile.mkdtemp(prefix=f"tarebar-s8-{name}-"))
    return base


def fake_gpus() -> list[GpuReading]:
    return [
        GpuReading(0, 0.61, 2048, 8192, 63.0, 140.0, False),
        GpuReading(1, 0.88, 7450, 8192, 79.0, 290.0, False),
    ]


def build_runtime(base: Path, *, clock: Any = None) -> ObservabilityRuntime:
    registry = MetricsRegistry()
    return ObservabilityRuntime(
        registry=registry,
        gpu_probe=GpuProbe(interval_seconds=0.0, runner=fake_gpus),
        alert_evaluator=AlertEvaluator(clock=clock) if clock else AlertEvaluator(),
        dlq=DlqService(JsonlDlqStore(base / "dlq.jsonl"), registry=registry),
        storage_policy=StoragePolicy(),
        storage_counters=StorageCounters(),
    )


def scrape(runtime: ObservabilityRuntime, **kwargs: Any) -> str:
    text = runtime.stage_metrics(**kwargs)
    problems = validate(parse(text))
    if problems:
        raise RuntimeError(f"scrape contract violated: {problems[:3]}")
    return text


def summary(text: str) -> dict[str, float]:
    samples = parse(text)
    values: dict[str, float] = {}
    for name in (
        "video_stage_latency_p50_ms",
        "video_stage_latency_p95_ms",
        "video_stage_latency_p99_ms",
        "video_gpu_vram_ratio",
        "video_dlq_pending",
        "video_storage_all_frame_write_attempts_total",
        "video_fleet_cameras",
        "video_fleet_running",
    ):
        value = scalar(samples, name)
        if value is not None:
            values[name] = value
    return values


def emit(name: str, payload: dict[str, Any]) -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / f"{name}.json"
    payload.setdefault("generated_at_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(json.dumps(payload, indent=2, default=str))
    print(f"evidence: {path}")
    gate = payload.get("gate", {})
    return 0 if all(gate.values()) else 1


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def platform_root() -> Path:
    return PLATFORM
