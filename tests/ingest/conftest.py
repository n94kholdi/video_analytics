"""Fixtures for the ingest gateway tests. No GPU and no live RTSP are required."""

from __future__ import annotations

from time import monotonic, sleep

import numpy as np
import pytest

from app.fleet.catalog import FleetCamera
from app.fleet.settings import FLEET_INTERVAL_SECONDS, FleetSettings
from app.ingest.config import IngestSettings
from app.ingest.gateway import FrameGateway
from app.ingest.tap import LocalFrameTap


def make_settings(**env: str) -> IngestSettings:
    overrides = {
        "VIDEO_ANALYTICS_INGEST_ENABLED": "true",
        "VIDEO_ANALYTICS_INGEST_FPS": "30",
        "VIDEO_ANALYTICS_INGEST_RECONNECT_SECONDS": "0.01",
        "VIDEO_ANALYTICS_INGEST_RECONNECT_MAX_SECONDS": "0.02",
        "VIDEO_ANALYTICS_INGEST_RING_BYTES_PER_CAMERA": str(2 * 1024 * 1024),
    }
    overrides.update(env)
    return IngestSettings.from_environ(overrides)


def wait_for_frame(tap: LocalFrameTap, key: str, timeout: float = 3.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        current = tap.latest(key)
        if current is not None:
            return current
        sleep(0.01)
    return None


@pytest.fixture
def settings() -> IngestSettings:
    return make_settings()


@pytest.fixture
def gateway(settings: IngestSettings) -> FrameGateway:
    instance = FrameGateway(settings)
    yield instance
    instance.stop()


@pytest.fixture
def tap(gateway: FrameGateway) -> LocalFrameTap:
    return LocalFrameTap(gateway)


@pytest.fixture
def fleet_camera() -> FleetCamera:
    return FleetCamera(
        camera_id="cam-a",
        name="Camera A",
        stream_url="synthetic://cam-a?width=160&height=90&fps=8",
        field_id="field-1",
        market_id="market-1",
        booth_id=None,
        queues=(),
        restricted_zones=(),
        signature="cam-a|synthetic",
    )


@pytest.fixture
def fleet_settings() -> FleetSettings:
    return FleetSettings(
        enabled=True,
        fps=8.0,
        interval_seconds=1 / 8.0,
        processing_width=640,
        refresh_seconds=30.0,
        max_cameras=32,
        reconnect_seconds=0.05,
        database_url=None,
        mediamtx_rtsp_url=None,
        expected_samples_per_minute=30,
        spatial_publish_seconds=30.0,
        tracker_type="bytetrack",
    )


def frame(color: int = 0, size: tuple[int, int] = (90, 160)) -> np.ndarray:
    height, width = size
    return np.full((height, width, 3), color, dtype=np.uint8)


__all__ = [
    "FLEET_INTERVAL_SECONDS",
    "FleetSettings",
    "frame",
    "make_settings",
    "wait_for_frame",
]
