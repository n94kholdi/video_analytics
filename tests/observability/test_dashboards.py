"""Alert rules and the dashboard only reference metrics the exporter serves."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from app.observability.dlq import DlqService, JsonlDlqStore
from app.observability.gpu import GpuProbe, GpuReading
from app.observability.prometheus import parse
from app.observability.registry import MetricsRegistry
from app.observability.runtime import ObservabilityRuntime
from app.observability.slo import AlertEvaluator
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import default_specs
from app.storage.policy import StorageCounters, StoragePolicy

PLATFORM = Path(__file__).resolve().parents[3]
OBS = PLATFORM / "docs" / "architecture" / "observability"
PROMQL_WORDS = {
    "sum", "by", "rate", "increase", "max", "min", "avg", "clamp_min",
    "job", "instance", "queue", "reason", "stage", "kind", "rule", "severity",
    "gpu", "camera_id", "le", "quantile", "histogram_quantile", "on",
    "ignoring", "group_left", "group_right", "absent", "or", "and", "unless",
    "without", "count", "irate", "delta", "predict_linear", "video",
}
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def exporter_metrics(tmp_path) -> set[str]:
    registry = MetricsRegistry()
    runtime = ObservabilityRuntime(
        registry=registry,
        gpu_probe=GpuProbe(
            interval_seconds=0.0,
            runner=lambda: [GpuReading(0, 0.5, 1000, 8192, 60.0, 100.0, False)],
        ),
        alert_evaluator=AlertEvaluator(),
        dlq=DlqService(JsonlDlqStore(tmp_path / "dlq.jsonl"), registry=registry),
        storage_policy=StoragePolicy(),
        storage_counters=StorageCounters(),
    )
    registry.observe("video_stage_latency", 10.0, {"stage": "light"})
    registry.inc("video_trigger_events_total", {"kind": "fired"})
    runtime.storage_counters.record_reject("skipped_frame")
    from app.management.publisher import PUBLISHER_METRICS

    PUBLISHER_METRICS.written("cam-1")
    PUBLISHER_METRICS.set_outbox("cam-1", files=1, oldest_age_seconds=0.0)
    queue_registry = QueueMetricsRegistry()
    spec = default_specs(environ={})["q.postprocess"]
    metrics = queue_registry.for_queue("q.postprocess", spec)
    metrics.set_gauges(depth=1, oldest_age_ms=1.0)
    metrics.increment("enqueued_total", 1)
    metrics.dropped("oldest", 0)
    extra = {
        "light_p95_ms": 10.0,
        "incident_p95_ms": 10.0,
        "queue_depth_ratio": 0.1,
        "queue_oldest_age_ms": 1.0,
        "vram_ratio": 0.1,
        "gpu_temperature_c": 40.0,
        "frame_age_p95_ms": 10.0,
        "drop_ratio": 0.0,
        "decode_error_ratio": 0.0,
        "outbox_age_seconds": 0.0,
        "dlq_pending": 0.0,
    }
    fleet = {
        "enabled": True,
        "running": 1,
        "workers": [
            {
                "cameraId": "cam-1",
                "status": "running",
                "processedFrames": 1,
                "lastFrameAgeSeconds": 1.0,
                "circuit": {"state": "closed", "consecutive_failures": 0},
            }
        ],
    }
    text = (
        queue_registry.render_prometheus()
        + runtime.stage_metrics(
            extra=extra,
            fleet_snapshot=fleet,
            publisher_snapshot={"max_outbox_age_seconds": 0.0},
        )
    )
    return {sample.name for sample in parse(text)}


def referenced_names(expr: str) -> set[str]:
    without_label_values = re.sub(r"\[\d+[smhdwy]\]", "", expr)
    without_label_values = re.sub(r'"[^"]*"', "", without_label_values)
    return {
        token
        for token in IDENTIFIER.findall(without_label_values)
        if token not in PROMQL_WORDS and not token.isdigit()
    }


def test_alert_rules_are_complete_and_reference_served_metrics(tmp_path) -> None:
    served = exporter_metrics(tmp_path)
    document = yaml.safe_load((OBS / "alerts.yml").read_text(encoding="utf-8"))
    rules = [rule for group in document["groups"] for rule in group["rules"]]
    assert len(rules) >= 10
    for rule in rules:
        assert rule["alert"]
        assert rule["expr"]
        assert rule["for"]
        assert rule["labels"]["severity"] in {"info", "warning", "critical"}
        assert "runbook_url" in rule["annotations"]
        missing = referenced_names(rule["expr"]) - served
        assert not missing, f"{rule['alert']} references unknown metrics {missing}"


def test_dashboard_panels_reference_served_metrics(tmp_path) -> None:
    served = exporter_metrics(tmp_path)
    dashboard = json.loads((OBS / "grafana-dashboard.json").read_text(encoding="utf-8"))
    panels = dashboard["panels"]
    assert len(panels) >= 10
    exprs: list[str] = []
    for panel in panels:
        assert panel["title"]
        assert panel["targets"], f"panel {panel['id']} has no query"
        exprs.extend(target["expr"] for target in panel["targets"])
    missing = set()
    for expr in exprs:
        missing |= referenced_names(expr) - served
    assert not missing, f"dashboard references unknown metrics {missing}"
    titles = " ".join(panel["title"] for panel in panels).lower()
    for needed in ("p95", "p99", "queue", "vram", "drop"):
        assert needed in titles


def test_scrape_config_lists_every_process(tmp_path) -> None:
    config = yaml.safe_load((OBS / "prometheus-scrape.yml").read_text(encoding="utf-8"))
    jobs = {job["job_name"] for job in config["scrape_configs"]}
    assert jobs == {"video-analytics", "inference-vlm", "ingest-gateway", "fruit-pipeline"}
    assert config["rule_files"] == ["/etc/prometheus/alerts.yml"]
