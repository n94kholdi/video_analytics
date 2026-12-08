"""HTTP surface and the remote tap used by fruit and incident services."""

from __future__ import annotations

from time import monotonic, sleep

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.ingest.gateway import FrameGateway
from app.ingest.service import create_router
from app.ingest.tap import HttpFrameTap, LocalFrameTap

from .conftest import wait_for_frame

BASE = "http://gateway.test"


@pytest.fixture
def client(gateway: FrameGateway):
    application = FastAPI()
    application.include_router(create_router(gateway))
    with TestClient(application) as test_client:
        yield test_client


def _fetcher(client: TestClient):
    def fetch(request):
        path = request.full_url[len(BASE):]
        response = client.request(
            request.get_method(),
            path,
            content=request.data,
            headers=dict(request.header_items()),
        )
        return response.status_code, dict(response.headers), response.content

    return fetch


def _register_and_wait(client: TestClient, url: str, camera_id: str) -> None:
    response = client.post(
        "/api/v1/ingest/cameras",
        json={"stream_url": url, "camera_id": camera_id},
    )
    assert response.status_code == 201, response.text


def test_register_and_read_frame_ref_and_jpeg(client: TestClient, gateway: FrameGateway, tap: LocalFrameTap) -> None:
    _register_and_wait(client, "synthetic://cam-a?width=160&height=90", "cam-a")
    gateway.start()
    assert wait_for_frame(tap, "cam-a") is not None

    ref_response = client.get("/api/v1/ingest/cameras/cam-a/ref")
    assert ref_response.status_code == 200
    payload = ref_response.json()
    assert payload["camera_id"] == "cam-a"
    assert payload["frame_age_ms"] < 1500
    assert payload["captured_at_utc"].endswith("+00:00")

    frame_response = client.get("/api/v1/ingest/cameras/cam-a/frame")
    assert frame_response.status_code == 200
    assert frame_response.headers["content-type"] == "image/jpeg"
    assert float(frame_response.headers["x-frame-age-ms"]) < 1500
    assert int(frame_response.headers["x-frame-sequence"]) >= 1
    assert frame_response.headers["x-frame-captured-at"]

    by_url = client.get("/api/v1/ingest/frame", params={"stream_url": "synthetic://cam-a?width=160&height=90"})
    assert by_url.status_code == 200
    too_old = client.get(
        "/api/v1/ingest/frame",
        params={"stream_url": "synthetic://cam-a?width=160&height=90", "max_age_ms": 0},
    )
    assert too_old.status_code == 425
    unknown = client.get("/api/v1/ingest/frame", params={"stream_url": "synthetic://nope"})
    assert unknown.status_code == 404


def test_status_readyz_and_metrics(client: TestClient, gateway: FrameGateway) -> None:
    assert client.get("/healthz").json()["status"] == "ok"
    gateway.start()
    assert client.get("/readyz").status_code == 200
    status = client.get("/api/v1/ingest/status").json()
    assert status["enabled"] is True
    assert status["decode"]["capacity_warning"]
    metrics = client.get("/api/v1/ingest/metrics")
    assert metrics.status_code == 200
    assert "ingest_frame_age_ms" in metrics.text


def test_window_endpoint_returns_refs(client: TestClient, gateway: FrameGateway, tap: LocalFrameTap) -> None:
    _register_and_wait(client, "synthetic://cam-a", "cam-a")
    gateway.start()
    assert wait_for_frame(tap, "cam-a") is not None
    sleep(0.1)
    from datetime import datetime, timedelta, timezone

    end = datetime.now(timezone.utc) + timedelta(seconds=1)
    start = end - timedelta(seconds=10)
    response = client.get(
        "/api/v1/ingest/cameras/cam-a/window",
        params={"start_utc": start.isoformat(), "end_utc": end.isoformat(), "frames": 4},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["source_kind"] == "ring_buffer"
    assert payload["ready"] is True
    assert payload["frames"]


def test_registration_refusal_carries_a_reason(gateway: FrameGateway) -> None:
    from app.ingest.config import IngestSettings

    tight = IngestSettings.from_environ(
        {
            "VIDEO_ANALYTICS_INGEST_ENABLED": "true",
            "VIDEO_ANALYTICS_INGEST_MAX_CAMERAS": "1",
        }
    )
    limited = FrameGateway(tight)
    application = FastAPI()
    application.include_router(create_router(limited))
    try:
        with TestClient(application) as client:
            assert client.post(
                "/api/v1/ingest/cameras", json={"stream_url": "synthetic://a"}
            ).status_code == 201
            refused = client.post(
                "/api/v1/ingest/cameras", json={"stream_url": "synthetic://b"}
            )
            assert refused.status_code == 429
            assert refused.json()["error"] == "max_cameras"
    finally:
        limited.stop()


def test_http_tap_reads_without_opening_a_stream(client: TestClient, gateway: FrameGateway, tap: LocalFrameTap) -> None:
    _register_and_wait(client, "synthetic://cam-a?width=160&height=90", "cam-a")
    gateway.start()
    assert wait_for_frame(tap, "cam-a") is not None

    remote = HttpFrameTap(BASE, fetcher=_fetcher(client))
    current = remote.latest("synthetic://cam-a?width=160&height=90")
    assert current is not None
    ref, frame = current
    assert ref.camera_id == "cam-a"
    assert frame.shape == (90, 160, 3)
    assert ref.age_ms < 5000

    sampled = remote.sample("synthetic://cam-a?width=160&height=90", count=2, interval_seconds=0.02)
    assert 1 <= len(sampled) <= 2
    assert all(item[1].shape == (90, 160, 3) for item in sampled)


def test_http_tap_registers_an_unknown_stream(client: TestClient, gateway: FrameGateway) -> None:
    gateway.start()
    remote = HttpFrameTap(BASE, fetcher=_fetcher(client))
    url = "synthetic://auto-reg?width=64&height=48"
    current = None
    deadline = monotonic() + 3.0
    while current is None and monotonic() < deadline:
        current = remote.latest(url)
        sleep(0.02)
    assert current is not None
    assert client.get("/api/v1/ingest/cameras").json()["cameras"][0]["camera_id"]


def test_http_tap_surfaces_a_transport_failure() -> None:
    def broken(request):
        raise OSError("connection refused")

    remote = HttpFrameTap(BASE, fetcher=broken)
    with pytest.raises(OSError):
        remote.latest("synthetic://cam-a")
