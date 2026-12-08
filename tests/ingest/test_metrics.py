"""Metrics: percentile math, bounded windows, bounded Prometheus labels."""

from __future__ import annotations

from app.ingest.metrics import AgeWindow, IngestMetrics, percentile, render_prometheus


def test_percentile_bounds() -> None:
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 0.5) == 6
    assert percentile(values, 0.95) == 10
    assert percentile([], 0.95) == 0.0


def test_age_window_is_bounded() -> None:
    window = AgeWindow(limit=100)
    for index in range(10_000):
        window.add(index)
    assert len(window) == 100
    assert window.percentiles()["max"] == 9999


def test_metrics_count_delivery_and_age() -> None:
    metrics = IngestMetrics(age_limit=16)
    for age in (10.0, 20.0, 30.0):
        metrics.record_delivery(age_ms=age)
    metrics.count("decode_errors", 3)
    snapshot = metrics.snapshot()
    assert snapshot["counters"]["frames_delivered"] == 3
    assert snapshot["counters"]["decode_errors"] == 3
    assert snapshot["frame_age_ms"]["p50"] == 20.0
    assert snapshot["frame_age_samples"] == 3


def test_terminal_status_flags_degradation() -> None:
    metrics = IngestMetrics(age_limit=8)
    for _ in range(8):
        metrics.record_delivery(age_ms=80.0)
    assert metrics.snapshot()["terminal_status"] == "degraded"


def test_prometheus_has_no_unbounded_labels() -> None:
    text = render_prometheus(
        metrics={
            "frame_age_ms": {"p50": 1.0, "p95": 2.0, "p99": 3.0, "max": 4.0},
            "counters": {"frames_decoded": 5, "decode_errors": 1},
        },
        cameras=[{"camera_id": "cam-a", "connected": True, "state_value": 2}],
        memory={"used_bytes": 10, "allocated_bytes": 20, "cap_bytes": 30},
        backend="cpu",
        backend_available=True,
        profile="auto",
    )
    assert 'ingest_frame_age_ms{quantile="p95"} 2.0' in text
    assert "ingest_decode_errors_total 1" in text
    assert 'ingest_camera_connected{camera_id="cam-a"} 1' in text
    assert "trace_id" not in text and "sequence" not in text
