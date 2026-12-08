"""Render the S8 scrape offline and prove the required families are present.

Used when Prometheus/Grafana are unavailable: the text file under
``docs/architecture/evidence/S8`` is the artifact, and the same parser the tests
use proves it is well formed.

    .venv/bin/python scripts/observability/export_scrape.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.observability.prometheus import parse, scalar, validate  # noqa: E402
from app.observability.runtime import (  # noqa: E402
    ObservabilityRuntime,
    _join,
)
from app.observability.dlq import DlqService, JsonlDlqStore  # noqa: E402
from app.observability.gpu import GpuProbe, GpuReading  # noqa: E402
from app.observability.registry import MetricsRegistry  # noqa: E402
from app.observability.slo import AlertEvaluator  # noqa: E402
from app.queue.metrics import QueueMetricsRegistry  # noqa: E402
from app.queue.specs import default_specs  # noqa: E402
from app.storage.policy import StorageCounters, StoragePolicy  # noqa: E402
from scripts.chaos._harness import fake_gpus  # noqa: E402
from app.management.publisher import PUBLISHER_METRICS  # noqa: E402

EVIDENCE = ROOT.parent / "docs" / "architecture" / "evidence" / "S8"


class Clock:
    def __init__(self) -> None:
        self.value = 1000.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def main() -> int:
    clock = Clock()
    registry = MetricsRegistry()
    runtime = ObservabilityRuntime(
        registry=registry,
        gpu_probe=GpuProbe(interval_seconds=0.0, runner=fake_gpus),
        alert_evaluator=AlertEvaluator(clock=clock),
        dlq=DlqService(JsonlDlqStore("/tmp/tarebar-s8-export-dlq.jsonl"), registry=registry),
        storage_policy=StoragePolicy(),
        storage_counters=StorageCounters(),
    )
    for value in (95.0, 110.0, 180.0, 400.0, 720.0):
        registry.observe("video_stage_latency", value, {"stage": "light"})
    for value in (800.0, 1200.0, 2400.0):
        registry.observe("video_stage_latency", value, {"stage": "incident"})
    registry.inc("video_trigger_events_total", {"kind": "fired"}, 3, help_text="Trigger path events by kind.")
    registry.inc("video_trigger_events_total", {"kind": "suppressed_cooldown"}, 7, help_text="Trigger path events by kind.")
    runtime.storage_counters.record_write("fruit_processed", 12345)
    runtime.storage_counters.record_write("human_event_evidence", 4096)
    PUBLISHER_METRICS.written("cam-1")
    PUBLISHER_METRICS.set_outbox("cam-1", files=4, oldest_age_seconds=12.0)

    queue_registry = QueueMetricsRegistry()
    depths = {"q.rt.light": (3, 8), "q.sam.fruit": (5, 32), "q.vlm.incident": (61, 64),
              "q.vlm.fruit": (0, 32), "q.postprocess": (1, 256)}
    for name, (depth, max_depth) in depths.items():
        spec = default_specs(environ={})[name]
        metrics = queue_registry.for_queue(name, spec)
        metrics.set_gauges(depth=depth, oldest_age_ms=depth * 120.0)
        metrics.increment("enqueued_total", 500)
        metrics.dropped("expired", 4)
    fleet = {
        "enabled": True,
        "cameras": 3,
        "running": 2,
        "workers": [
            {"cameraId": "cam-1", "status": "running", "processedFrames": 900,
             "lastFrameAgeSeconds": 0.42, "circuit": {"state": "closed", "consecutive_failures": 0}},
            {"cameraId": "cam-2", "status": "running", "processedFrames": 880,
             "lastFrameAgeSeconds": 0.51, "circuit": {"state": "closed", "consecutive_failures": 0}},
            {"cameraId": "cam-3", "status": "circuit_open", "processedFrames": 100,
             "lastFrameAgeSeconds": 44.0, "circuit": {"state": "open", "consecutive_failures": 5}},
        ],
    }
    runtime.assess(queue_snapshots=queue_registry.snapshots(), fleet_snapshot=fleet,
                   extra={"light_p95_ms": 720.0, "incident_p95_ms": 2400.0})
    clock.advance(61)
    text = _join([
        queue_registry.render_prometheus(),
        runtime.stage_metrics(
            queue_snapshots=queue_registry.snapshots(),
            fleet_snapshot=fleet,
            publisher_snapshot=PUBLISHER_METRICS.snapshot(),
        ),
    ])
    problems = validate(parse(text))
    if problems:
        print("\n".join(problems))
        return 1
    samples = parse(text)
    required = {
        "video_stage_latency_p95_ms": {"stage": "light"},
        "video_stage_latency_p99_ms": {"stage": "light"},
        "video_queue_depth": {"queue": "q.vlm.incident"},
        "video_queue_dropped_total": {"queue": "q.rt.light", "reason": "expired"},
        "video_gpu_vram_ratio": {"gpu": "1"},
        "video_camera_circuit_open": {"camera_id": "cam-3"},
        "video_trigger_events_total": {"kind": "fired"},
        "video_persistence_outbox_oldest_age_seconds": {"camera_id": "cam-1"},
        "video_slo_alert": {"rule": "gpu_temperature"},
        "video_dlq_pending": {},
        "video_storage_all_frame_write_attempts_total": {},
    }
    missing = [
        f"{name}{labels}" for name, labels in required.items()
        if scalar(samples, name, **labels) is None
    ]
    if missing:
        print("missing required series:", missing)
        return 1
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    output = EVIDENCE / "metrics-scrape.txt"
    output.write_text(text, encoding="utf-8")
    print("\n".join(text.splitlines()[:10]))
    print(f"... {len(text.splitlines())} lines")
    print(f"evidence: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
