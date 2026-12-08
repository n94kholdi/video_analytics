"""Acceptance: no consumer opens RTSP when the ingest gate is on.

The guard replaces ``cv2.VideoCapture`` with a tripwire. If any consumer still
opens a stream, the test fails instead of silently passing with two connections.
"""

from __future__ import annotations

from itertools import islice
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

from app.api.frames import grab_stream_frame, iter_mjpeg_preview
from app.fleet.catalog import FleetCamera
from app.fleet.settings import FleetSettings
from app.fleet.worker import CameraWorker
from app.ingest.gateway import FrameGateway
from app.ingest.source import RingCapture, fleet_capture_factory
from app.ingest.tap import LocalFrameTap, set_tap
from app.insights.service import VideoInsightError, extract_stream_frames

from .conftest import wait_for_frame

STREAM = "synthetic://acceptance?width=160&height=90"


@pytest.fixture
def gateway_enabled(gateway: FrameGateway, monkeypatch):
    monkeypatch.setenv("VIDEO_ANALYTICS_INGEST_ENABLED", "true")
    tap = LocalFrameTap(gateway)
    set_tap(tap)
    gateway.register(STREAM, camera_id="acceptance")
    gateway.start()
    assert wait_for_frame(tap, "acceptance") is not None
    try:
        yield gateway
    finally:
        set_tap(None)


@pytest.fixture
def no_rtsp(monkeypatch):
    calls: list[str] = []

    def tripwire(url, *args, **kwargs):
        calls.append(url)
        raise AssertionError(f"RTSP opened by a consumer: {url}")

    monkeypatch.setattr(cv2, "VideoCapture", tripwire)
    return calls


def test_still_capture_uses_the_ring(gateway_enabled, no_rtsp) -> None:
    frame = grab_stream_frame(STREAM, timeout_seconds=1.0)
    assert frame.shape == (90, 160, 3)
    assert no_rtsp == []


def test_incident_sampling_uses_the_ring(gateway_enabled, no_rtsp) -> None:
    frames = extract_stream_frames(STREAM, num_frames=3, sample_interval_seconds=0.02)
    assert len(frames) == 3
    assert all(item.shape == (90, 160, 3) for item in frames)
    assert no_rtsp == []


def test_mjpeg_preview_uses_the_ring(gateway_enabled, no_rtsp) -> None:
    chunks = list(islice(iter_mjpeg_preview(STREAM, fps=30, timeout_seconds=1.0), 2))
    assert len(chunks) == 2
    assert chunks[0].startswith(b"--frame")
    assert no_rtsp == []


def test_light_worker_reads_the_ring(gateway_enabled, fleet_camera: FleetCamera, fleet_settings: FleetSettings, no_rtsp) -> None:
    pipeline = StubPipeline()
    tap = LocalFrameTap(gateway_enabled)
    worker = CameraWorker(
        fleet_camera,
        fleet_settings,
        detector=object(),  # type: ignore[arg-type]
        detector_lock=__import__("threading").Lock(),
        capture_factory=lambda url: RingCapture(url, tap, max_age_ms=2000),
        pipeline=pipeline,
    )
    worker.start()
    deadline = monotonic() + 3.0
    while monotonic() < deadline and worker.processed_frames < 2:
        sleep(0.02)
    worker.stop()
    assert worker.processed_frames >= 2
    assert pipeline.frames >= 2
    assert no_rtsp == []


def test_fleet_factory_selects_ring_when_enabled(gateway_enabled, monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_ANALYTICS_INGEST_ENABLED", "true")
    factory = fleet_capture_factory()
    capture = factory(STREAM)
    assert isinstance(capture, RingCapture)
    asserted, frame = capture.read()
    assert asserted and frame is not None
    capture.release()


def test_rollback_flag_keeps_the_legacy_path(monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_ANALYTICS_INGEST_ENABLED", "false")
    set_tap(None)
    calls: list[str] = []

    class Legacy:
        def __init__(self, url, *args, **kwargs):
            calls.append(url)

        def isOpened(self):  # noqa: N802
            return False

        def release(self):  # noqa: N802
            return None

    monkeypatch.setattr(cv2, "VideoCapture", Legacy)
    with pytest.raises(Exception):
        grab_stream_frame("rtsp://mediamtx:8554/legacy", timeout_seconds=0.2)
    assert calls == ["rtsp://mediamtx:8554/legacy"]

    factory = fleet_capture_factory()
    assert factory is __import__("app.fleet.worker", fromlist=["open_capture"]).open_capture


def test_disabled_gate_does_not_call_a_remote_gateway(monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_ANALYTICS_INGEST_ENABLED", "false")
    set_tap(None)
    calls: list[str] = []

    class Legacy:
        def __init__(self, url, *args, **kwargs):
            calls.append(url)

        def isOpened(self):  # noqa: N802
            return False

        def release(self):  # noqa: N802
            return None

    monkeypatch.setattr(cv2, "VideoCapture", Legacy)
    with pytest.raises(Exception):
        extract_stream_frames("rtsp://mediamtx:8554/legacy", num_frames=1, sample_interval_seconds=0.0)
    assert calls == ["rtsp://mediamtx:8554/legacy"]


def test_sample_frames_reports_a_gap_instead_of_opening_a_stream(gateway_enabled, no_rtsp, monkeypatch) -> None:
    from app.insights.service import extract_stream_frames as extract

    # A camera that the gateway knows but that has never produced a frame.
    empty = "synthetic://empty?fail_rate=1.0&width=64&height=48"
    gateway_enabled.register(empty, camera_id="empty")
    with pytest.raises(VideoInsightError):
        extract(empty, num_frames=2, sample_interval_seconds=0.01)
    assert no_rtsp == []


class StubPipeline:
    def __init__(self) -> None:
        self.frames = 0
        self.processed_frames = 0
        self.closed = False

    def process(self, frame: np.ndarray) -> dict[str, object]:
        self.frames += 1
        self.processed_frames += 1
        return {"current_people": 1, "queue_length": 0}

    def close(self) -> None:
        self.closed = True


def test_ring_capture_fails_closed_when_gateway_is_unreachable(monkeypatch) -> None:
    from app.ingest.tap import TapError

    class DeadTap:
        available = True

        def latest(self, key, *, max_age_ms=None):
            raise TapError("gateway_unreachable")

        def sample(self, key, *, count, interval_seconds):
            raise TapError("gateway_unreachable")

        def ensure(self, stream_url, **kwargs):
            raise TapError("gateway_unreachable")

    capture = RingCapture("rtsp://mediamtx:8554/cam", DeadTap(), wait_seconds=0.05)
    assert capture.isOpened() is False
    ok, frame = capture.read()
    assert ok is False and frame is None
    assert capture.last_error and "gateway_unavailable" in capture.last_error
    capture.release()
