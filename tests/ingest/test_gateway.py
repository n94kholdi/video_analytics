"""Gateway: one owner per camera, reconnect, memory admission, frame age."""

from __future__ import annotations

from time import monotonic, sleep

import pytest

from app.ingest.gateway import FrameGateway, GatewayError
from app.ingest.tap import LocalFrameTap

from .conftest import make_settings, wait_for_frame


def test_gateway_feeds_ring_and_reports_frame_age(gateway: FrameGateway, tap: LocalFrameTap) -> None:
    gateway.register("synthetic://cam-a?width=160&height=90", camera_id="cam-a")
    gateway.start()
    current = wait_for_frame(tap, "cam-a")
    assert current is not None
    ref, frame = current
    assert ref.camera_id == "cam-a"
    assert ref.sequence >= 1
    assert ref.decode_backend == "synthetic"
    assert frame.shape == (90, 160, 3)
    assert ref.age_ms < gateway.settings.light_ttl_ms

    status = gateway.status()
    assert status["camera_count"] == 1
    assert status["synthetic_streams"] == 1
    assert status["decode"]["active"] == "synthetic"
    assert status["frame_age_ms"]["p95"] < gateway.settings.light_ttl_ms
    assert status["ring"]["allocated_bytes"] <= status["ring"]["cap_bytes"]


def test_only_one_worker_thread_per_camera(gateway: FrameGateway) -> None:
    gateway.register("synthetic://cam-a", camera_id="cam-a")
    gateway.start()
    gateway.start()
    wait_for_frame(LocalFrameTap(gateway), "cam-a")
    entry = gateway.resolve("cam-a")
    assert entry is not None
    assert sum(1 for thread in __import__("threading").enumerate() if thread.name == "ingest-cam-a") == 1
    gateway.start()
    assert entry.ring.latest_ref().sequence > 0


def test_second_register_of_same_url_is_idempotent(gateway: FrameGateway) -> None:
    first = gateway.register("synthetic://cam-a", camera_id="cam-a")
    second = gateway.register("synthetic://cam-a")
    assert first is second
    assert gateway.status()["camera_count"] == 1


def test_memory_budget_refuses_extra_camera(gateway: FrameGateway, settings) -> None:
    tight = FrameGateway(
        make_settings(
            VIDEO_ANALYTICS_INGEST_RING_BYTES_PER_CAMERA=str(100 * 1024),
            VIDEO_ANALYTICS_INGEST_RING_TOTAL_BYTES=str(200 * 1024),
        )
    )
    try:
        tight.register("synthetic://cam-a", camera_id="cam-a")
        tight.register("synthetic://cam-b", camera_id="cam-b")
        with pytest.raises(GatewayError) as excinfo:
            tight.register("synthetic://cam-c", camera_id="cam-c")
        assert excinfo.value.reason == "memory_budget"
        assert tight.status()["camera_count"] == 2
        assert tight.status()["refusals"] == 1
        allocated = tight.memory()["allocated_bytes"]
        assert allocated <= tight.settings.ring_total_bytes
    finally:
        tight.stop()


def test_max_camera_cap_refuses_with_reason() -> None:
    capped = FrameGateway(
        make_settings(VIDEO_ANALYTICS_INGEST_MAX_CAMERAS="1"), started=False
    )
    try:
        capped.register("synthetic://cam-a", camera_id="cam-a")
        with pytest.raises(GatewayError) as excinfo:
            capped.register("synthetic://cam-b", camera_id="cam-b")
        assert excinfo.value.reason == "max_cameras"
    finally:
        capped.stop()


def test_decode_failures_reconnect_without_losing_the_thread(gateway: FrameGateway) -> None:
    entry = gateway.register(
        "synthetic://flaky?fail_rate=1.0&width=64&height=48", camera_id="flaky"
    )
    gateway.start()
    deadline = monotonic() + 3.0
    while monotonic() < deadline and entry.decode_errors < 2:
        sleep(0.02)
    assert entry.decode_errors >= 2
    assert entry.reconnects >= 1
    assert entry.thread is not None and entry.thread.is_alive()
    assert entry.state in {"reconnect", "open", "connecting", "running"}


def test_unregister_stops_the_worker(gateway: FrameGateway) -> None:
    entry = gateway.register("synthetic://cam-a", camera_id="cam-a")
    gateway.start()
    wait_for_frame(LocalFrameTap(gateway), "cam-a")
    assert gateway.unregister("cam-a") is True
    sleep(0.2)
    assert entry.thread is not None and not entry.thread.is_alive()
    assert gateway.status()["camera_count"] == 0


def test_latest_rejects_frame_older_than_the_consumer_ttl(
    gateway: FrameGateway, tap: LocalFrameTap
) -> None:
    gateway.register("synthetic://cam-a", camera_id="cam-a")
    gateway.start()
    assert wait_for_frame(tap, "cam-a") is not None
    assert tap.latest("cam-a", max_age_ms=0) is None
    assert gateway.metrics.counters.consumer_rejections == 1


def test_synthetic_streams_are_labelled(gateway: FrameGateway) -> None:
    gateway.register("synthetic://cam-a", camera_id="cam-a")
    gateway.start()
    status = gateway.status()
    assert status["synthetic_streams"] == 1
    assert all(camera["synthetic"] for camera in status["cameras"])


def test_prometheus_exposes_age_errors_and_ring(gateway: FrameGateway, tap: LocalFrameTap) -> None:
    gateway.register("synthetic://cam-a", camera_id="cam-a")
    gateway.start()
    wait_for_frame(tap, "cam-a")
    text = gateway.prometheus()
    assert 'ingest_frame_age_ms{quantile="p95"}' in text
    assert 'ingest_camera_decode_errors_total{camera_id="cam-a"}' in text
    assert 'ingest_ring_bytes{kind="cap"}' in text
    assert 'ingest_camera_connected{camera_id="cam-a"} 1' in text
