"""The scrape carries every S8 stage, and the DLQ API inspects and replays."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.observability.api import create_observability_router
from app.observability.dlq import DlqService, JsonlDlqStore
from app.observability.gpu import GpuProbe, GpuReading
from app.observability.prometheus import parse, scalar, validate
from app.observability.registry import MetricsRegistry
from app.observability.runtime import ObservabilityRuntime
from app.observability.slo import AlertEvaluator
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import default_specs
from app.storage.policy import StorageCounters, StoragePolicy
from app.queue.testing import make_envelope
from datetime import datetime, timezone


def fake_gpus() -> list[GpuReading]:
    return [
        GpuReading(0, 0.55, 1024, 8192, 61.0, 120.0, False),
        GpuReading(1, 0.92, 7800, 8192, 88.0, 300.0, True),
    ]


def build_runtime(tmp_path, clock) -> ObservabilityRuntime:
    registry = MetricsRegistry()
    return ObservabilityRuntime(
        registry=registry,
        gpu_probe=GpuProbe(interval_seconds=0.0, runner=fake_gpus),
        alert_evaluator=AlertEvaluator(clock=clock),
        dlq=DlqService(JsonlDlqStore(tmp_path / "dlq.jsonl"), registry=registry),
        storage_policy=StoragePolicy(),
        storage_counters=StorageCounters(),
    )


def test_scrape_exposes_p95_p99_queue_vram_drop_and_circuit(clock, tmp_path) -> None:
    runtime = build_runtime(tmp_path, clock)
    for value in (100.0, 200.0, 300.0, 400.0):
        runtime.registry.observe("video_stage_latency", value, {"stage": "light"})
    runtime.storage_counters.record_reject("skipped_frame")
    runtime.storage_counters.record_write("fruit_processed", 10)

    queue_registry = QueueMetricsRegistry()
    spec = default_specs(environ={})["q.vlm.incident"]
    metrics = queue_registry.for_queue("q.vlm.incident", spec)
    metrics.set_gauges(depth=int(spec.max_depth * 0.95), oldest_age_ms=1000.0)
    metrics.increment("enqueued_total", 10)
    metrics.dropped("oldest", 2)

    fleet = {
        "enabled": True,
        "cameras": 2,
        "running": 1,
        "workers": [
            {
                "cameraId": "cam-1",
                "status": "circuit_open",
                "processedFrames": 3,
                "lastFrameAgeSeconds": 42.0,
                "circuit": {"state": "open", "consecutive_failures": 5},
            }
        ],
    }
    publisher = {
        "cameras": {"cam-1": {"counters": {}, "gauges": {"outbox_files": 2}}},
        "max_outbox_age_seconds": 400.0,
    }
    snapshots = queue_registry.snapshots()
    runtime.assess(
        queue_snapshots=snapshots, fleet_snapshot=fleet, publisher_snapshot=publisher
    )
    clock.advance(61)
    text = (
        queue_registry.render_prometheus()
        + runtime.stage_metrics(
            queue_snapshots=snapshots,
            fleet_snapshot=fleet,
            publisher_snapshot=publisher,
        )
    )
    problems = validate(parse(text))
    assert problems == []
    samples = parse(text)
    assert scalar(samples, "video_queue_depth", queue="q.vlm.incident") == 60.0
    assert scalar(samples, "video_stage_latency_p95_ms", stage="light") == 400.0
    assert scalar(samples, "video_stage_latency_p99_ms", stage="light") == 400.0
    assert scalar(samples, "video_gpu_vram_ratio", gpu="1") == pytest.approx(0.9521, abs=0.001)
    assert scalar(samples, "video_camera_circuit_open", camera_id="cam-1") == 1.0
    assert scalar(samples, "video_storage_frames_rejected_total", reason="skipped_frame") == 1.0
    assert scalar(samples, "video_dlq_pending") == 0.0
    assert scalar(samples, "video_fleet_running") == 1.0
    assert scalar(samples, "video_slo_value", rule="queue_depth_high") == pytest.approx(0.9375)
    assert scalar(samples, "video_slo_alert", rule="vram_high") == 1.0
    assert scalar(samples, "video_slo_alert", rule="gpu_temperature") == 1.0


def test_slo_alert_fires_and_resolves_from_simulated_breach(clock, tmp_path) -> None:
    runtime = build_runtime(tmp_path, clock)
    snapshots = [
        SimpleNamespace(depth=60, max_depth=64, oldest_age_ms=1000.0,
                        enqueued_total=10, dropped_total={})
    ]
    runtime.assess(queue_snapshots=snapshots)
    clock.advance(31)
    firing = runtime.assess(queue_snapshots=snapshots)
    assert any(item["rule"] == "queue_depth_high" and item["firing"] for item in firing)
    clock.advance(1)
    snapshots[0].depth = 1
    resolved = runtime.assess(queue_snapshots=snapshots)
    queue_rule = next(item for item in resolved if item["rule"] == "queue_depth_high")
    assert queue_rule["firing"] is False
    assert queue_rule["resolved_at"] is not None


def test_dlq_api_inspects_replays_and_rejects_second_replay(clock, tmp_path) -> None:
    runtime = build_runtime(tmp_path, clock)
    envelope = make_envelope(
        "q.postprocess", clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    )
    runtime.dlq.capture_mapping(
        queue="q.postprocess",
        reason="consumer_error",
        attempts=3,
        failed_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        envelope=envelope.model_dump(mode="json"),
    )
    app = FastAPI()
    app.include_router(
        create_observability_router(
            runtime_provider=lambda: runtime,
            queue_provider=lambda: [],
            fleet_provider=lambda: {},
        )
    )
    client = TestClient(app)
    listing = client.get("/api/v1/dlq")
    assert listing.status_code == 200
    body = listing.json()["data"]
    assert len(body["records"]) == 1
    record_id = body["records"][0]["record_id"]
    assert body["records"][0]["reason"] == "consumer_error"

    dry = client.post(f"/api/v1/dlq/{record_id}/replay", json={"dry_run": True})
    assert dry.status_code == 200
    assert dry.json()["data"]["would_replay"] is True

    blocked = client.post(f"/api/v1/dlq/{record_id}/replay", json={})
    assert blocked.status_code == 409
    assert "sink_unavailable" in blocked.json()["detail"]

    runtime.dlq.set_replay_sink(lambda payload: "accepted")
    replayed = client.post(f"/api/v1/dlq/{record_id}/replay", json={})
    assert replayed.status_code == 200
    assert replayed.json()["data"]["replayed"] is True
    again = client.post(f"/api/v1/dlq/{record_id}/replay", json={})
    assert again.status_code == 409
    assert again.json()["detail"] == "already_replayed"
    assert client.get("/api/v1/observability/status").status_code == 200
