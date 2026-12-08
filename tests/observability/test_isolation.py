"""Failure isolation: one camera, a dead ingest endpoint, and a DB outage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from time import sleep

import pytest

from app.fleet.catalog import FleetCamera
from app.fleet.settings import FleetSettings
from app.fleet.worker import CameraWorker
from app.management.publisher import PUBLISHER_METRICS, MinutePublisher
from app.observability.circuit import CircuitBreaker


class FakePipeline:
    def __init__(self) -> None:
        self.processed_frames = 0

    def process(self, frame: object) -> dict[str, object]:
        self.processed_frames += 1
        return {"current_people": 1}

    def close(self) -> None:
        pass


class GoodCapture:
    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        return True

    def read(self) -> tuple[bool, object]:
        return True, SimpleNamespace(size=1)

    def release(self) -> None:
        pass


def camera(camera_id: str) -> FleetCamera:
    return FleetCamera(
        camera_id=camera_id,
        name=camera_id,
        stream_url=f"rtsp://example/{camera_id}",
        field_id=None,
        market_id=None,
        booth_id=None,
        queues=(),
        restricted_zones=(),
        signature=f"{camera_id}-sig",
    )


def settings() -> FleetSettings:
    base = FleetSettings.from_environ({"VIDEO_ANALYTICS_FLEET_ENABLED": "true"})
    return replace(
        base,
        interval_seconds=0.01,
        reconnect_seconds=0.01,
        breaker_failure_threshold=2,
        breaker_open_seconds=30.0,
        breaker_jitter_ratio=0.0,
    )


def test_broken_camera_does_not_stop_the_healthy_one() -> None:
    fleet = settings()
    healthy = CameraWorker(
        camera("cam-good"),
        fleet,
        detector=object(),
        detector_lock=__import__("threading").Lock(),
        capture_factory=lambda url: GoodCapture(),
        pipeline=FakePipeline(),
    )

    def refuse(url: str) -> object:
        raise RuntimeError("camera unreachable")

    broken = CameraWorker(
        camera("cam-bad"),
        fleet,
        detector=object(),
        detector_lock=__import__("threading").Lock(),
        capture_factory=refuse,
        pipeline=FakePipeline(),
    )
    healthy.start()
    broken.start()
    try:
        sleep(0.2)
        assert healthy.is_alive() is True
        assert healthy.processed_frames >= 1
        assert broken.breaker.state == "open"
        snapshot = broken.snapshot()
        assert snapshot["status"] == "circuit_open"
        assert snapshot["circuit"]["consecutive_failures"] >= 2
        assert snapshot["lastFrameAgeSeconds"] is None
    finally:
        healthy.stop(timeout=1.0)
        broken.stop(timeout=1.0)


def test_breaker_cooldown_is_isolated_per_camera() -> None:
    bad = CircuitBreaker("cam-bad")
    good = CircuitBreaker("cam-good")
    for _ in range(bad.config.failure_threshold):
        bad.record_failure()
    assert bad.allow() is False
    assert good.allow() is True
    assert good.state == "closed"


def test_outbox_survives_an_unreachable_ingest_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIDEO_ANALYTICS_INGEST_URL", "http://127.0.0.1:9/minutes")
    monkeypatch.setenv("ANALYTICS_OUTBOX_DIR", str(tmp_path))
    monkeypatch.setenv("ANALYTICS_PUBLISH_INTERVAL_SECONDS", "0")
    publisher = MinutePublisher("cam-outbox")
    try:
        publisher.observe({"current_people": 4, "entry_count": 1, "exit_count": 0})
        publisher.close()
        files = list(tmp_path.rglob("*.json"))
        assert files, "the outbox must still hold the observation"
        assert publisher._send(files[0]) is False
        summary = PUBLISHER_METRICS.snapshot()
        assert summary["cameras"]["cam-outbox"]["counters"]["ingest_unavailable_total"] >= 1
        assert summary["max_outbox_age_seconds"] >= 0.0
    finally:
        publisher.close()


def test_database_outage_fails_readiness_not_liveness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import main

    monkeypatch.setattr(main.inference_backend, "ready", lambda: True)
    monkeypatch.setattr(main.analytics_repository, "health", lambda: False)
    monkeypatch.setattr(
        main.fleet_supervisor,
        "status",
        lambda: {"enabled": True, "cameras": 32, "circuitOpen": 1, "workers": []},
    )
    readiness = main.readiness()
    assert readiness["ready"] is False
    assert readiness["analytics_store_ready"] is False
    assert readiness["camera_circuit_open"] == 1
    liveness = main.liveness()
    assert liveness["status"] == "ok"


def test_camera_failure_does_not_change_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import main

    monkeypatch.setattr(main.inference_backend, "ready", lambda: True)
    monkeypatch.setattr(main.analytics_repository, "health", lambda: True)
    monkeypatch.setattr(
        main.fleet_supervisor,
        "status",
        lambda: {
            "enabled": True,
            "cameras": 32,
            "circuitOpen": 5,
            "workers": [{"cameraId": "cam-1", "circuit": {"state": "open"}}],
        },
    )
    readiness = main.readiness()
    assert readiness["ready"] is True
    assert readiness["camera_circuit_open"] == 5
