"""Prometheus exposition parser and bounded-label contract."""

from __future__ import annotations

import math

import pytest

from app.observability.prometheus import PrometheusParseError, parse, scalar, validate
from app.observability.registry import MetricContractError, MetricsRegistry


def test_parse_reads_type_help_and_labels() -> None:
    text = (
        "# HELP ingest_frame_age_ms Delivered frame age in milliseconds.\n"
        "# TYPE ingest_frame_age_ms gauge\n"
        'ingest_frame_age_ms{quantile="p95"} 37.25\n'
        "# TYPE ingest_camera_connected gauge\n"
        'ingest_camera_connected{camera_id="cam-1"} 1\n'
    )
    samples = parse(text)
    assert [item.name for item in samples] == [
        "ingest_frame_age_ms",
        "ingest_camera_connected",
    ]
    assert samples[0].labels == {"quantile": "p95"}
    assert samples[0].metric_type == "gauge"
    assert samples[0].help_text.startswith("Delivered")
    assert scalar(samples, "ingest_camera_connected", camera_id="cam-1") == 1.0
    assert validate(samples) == []


def test_parse_handles_escaped_values() -> None:
    samples = parse('# TYPE a gauge\na{note="x\\"y"} 1\n')
    assert samples[0].labels["note"] == 'x"y'


def test_parse_rejects_malformed_lines() -> None:
    with pytest.raises(PrometheusParseError):
        parse("not a metric line")


def test_validate_detects_duplicate_series() -> None:
    samples = parse("# TYPE a gauge\na{x=\"1\"} 1\na{x=\"1\"} 2\n")
    assert any("duplicate series" in problem for problem in validate(samples))


def test_registry_renders_counter_gauge_and_percentiles() -> None:
    registry = MetricsRegistry()
    registry.inc("video_queue_dropped_total", {"queue": "q.rt.light", "reason": "oldest"})
    registry.set("video_queue_depth", 3, {"queue": "q.rt.light"})
    for value in (10, 20, 30, 40, 50):
        registry.observe("video_stage_latency", value, {"stage": "light"})
    text = registry.render()
    samples = parse(text)
    assert validate(samples) == []
    assert scalar(samples, "video_queue_depth", queue="q.rt.light") == 3.0
    assert (
        scalar(
            samples,
            "video_queue_dropped_total",
            queue="q.rt.light",
            reason="oldest",
        )
        == 1.0
    )
    assert scalar(samples, "video_stage_latency_p50_ms", stage="light") == 30.0
    assert scalar(samples, "video_stage_latency_p95_ms", stage="light") == 50.0
    assert scalar(samples, "video_stage_latency_count_total", stage="light") == 5.0


def test_registry_rejects_unbounded_labels() -> None:
    registry = MetricsRegistry()
    with pytest.raises(MetricContractError):
        registry.inc("video_x_total", {"message_id": "a" * 200})
    with pytest.raises(MetricContractError):
        registry.inc("video_x_total", {f"k{index}": "v" for index in range(20)})
    with pytest.raises(MetricContractError):
        registry.set("video_x", math.nan)


def test_registry_declares_type_once_per_family() -> None:
    registry = MetricsRegistry()
    registry.inc("video_x_total")
    registry.inc("video_x_total")
    lines = [line for line in registry.render().splitlines() if line.startswith("# TYPE")]
    assert lines == ["# TYPE video_x_total counter"]
