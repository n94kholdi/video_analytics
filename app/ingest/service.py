"""HTTP surface of the ingest gateway.

Other services (fruit, incident VLM, dashboards) use this instead of opening an
RTSP session. Frame bytes are served from the ring; timestamps travel in
headers so a consumer cannot substitute its own processing clock.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from fastapi import APIRouter, FastAPI, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.ingest.config import IngestSettings
from app.ingest.gateway import FrameGateway, GatewayError, get_gateway
from app.ingest.ring import RingSlot


class CameraRegistration(BaseModel):
    stream_url: str = Field(min_length=1, max_length=2048)
    camera_id: str | None = Field(default=None, max_length=128)
    fps: float | None = Field(default=None, gt=0, le=60)


class SampleRequest(BaseModel):
    stream_url: str = Field(min_length=1, max_length=2048)
    count: int = Field(default=8, ge=1, le=16)
    interval_ms: int = Field(default=750, ge=0, le=60_000)
    max_age_ms: float | None = Field(default=None, ge=0)


def _headers(slot: RingSlot) -> dict[str, str]:
    ref = slot.ref
    return {
        "X-Frame-Camera-Id": ref.camera_id,
        "X-Frame-Sequence": str(ref.sequence),
        "X-Frame-Age-Ms": f"{ref.age_ms:.3f}",
        "X-Frame-Captured-At": ref.captured_at_utc.astimezone(timezone.utc).isoformat(),
        "X-Frame-Monotonic-Ts": f"{ref.monotonic_ts:.6f}",
        "X-Frame-TTL-Ms": str(ref.ttl_ms),
        "X-Frame-Decode-Backend": ref.decode_backend,
        "Cache-Control": "no-store",
    }


def _frame_headers(slot: RingSlot) -> dict[str, str]:
    headers = _headers(slot)
    headers["X-Frame-Width"] = str(slot.ref.width)
    headers["X-Frame-Height"] = str(slot.ref.height)
    return headers


def _jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise GatewayError("jpeg encode failed", reason="encode_failed", status_code=500)
    return encoded.tobytes()


def create_router(gateway: FrameGateway) -> APIRouter:
    router = APIRouter()

    @router.get("/healthz")
    def healthz() -> dict[str, object]:
        return {"status": "ok", "process": "ingest-gateway"}

    @router.get("/readyz")
    def readyz() -> JSONResponse:
        ready = gateway.running
        payload = {
            "ready": ready,
            "backend": gateway.backend,
            "fallback_reason": gateway.fallback_reason,
            "cameras": len(gateway.cameras()),
        }
        return JSONResponse(payload, status_code=200 if ready else 503)

    @router.get("/api/v1/ingest/status")
    def status() -> dict[str, object]:
        return gateway.status()

    @router.get("/api/v1/ingest/metrics")
    def metrics() -> Response:
        text = gateway.prometheus(profile=gateway.settings.decode_backend)
        return Response(content=text, media_type="text/plain; version=0.0.4")

    @router.post("/api/v1/ingest/cameras", status_code=201)
    def register(payload: CameraRegistration) -> JSONResponse:
        try:
            entry = gateway.register(
                payload.stream_url, camera_id=payload.camera_id, fps=payload.fps
            )
        except GatewayError as exc:
            return JSONResponse(
                {"error": exc.reason, "detail": str(exc)}, status_code=exc.status_code
            )
        return JSONResponse(entry.payload(), status_code=201)

    @router.get("/api/v1/ingest/cameras")
    def cameras() -> dict[str, object]:
        return {"cameras": gateway.cameras(), "ring": gateway.memory()}

    @router.delete("/api/v1/ingest/cameras/{camera_id}")
    def unregister(camera_id: str) -> dict[str, object]:
        removed = gateway.unregister(camera_id)
        return {"camera_id": camera_id, "removed": removed}

    @router.get("/api/v1/ingest/cameras/{camera_id}/ref")
    def latest_ref(camera_id: str) -> JSONResponse:
        entry = gateway.resolve(camera_id)
        if entry is None:
            return JSONResponse({"error": "unknown_camera"}, status_code=404)
        slot = entry.ring.latest()
        if slot is None:
            return JSONResponse({"error": "no_frame_yet"}, status_code=503)
        gateway.metrics.record_delivery(age_ms=slot.ref.age_ms)
        return JSONResponse(slot.ref.as_dict())

    @router.get("/api/v1/ingest/cameras/{camera_id}/frame")
    def latest_frame(camera_id: str) -> Response:
        slot = _latest_slot(gateway, camera_id)
        if slot is None:
            return JSONResponse({"error": "no_frame_yet"}, status_code=503)
        gateway.metrics.record_delivery(age_ms=slot.ref.age_ms)
        return Response(
            content=_jpeg(slot.frame),
            media_type="image/jpeg",
            headers=_frame_headers(slot),
        )

    @router.get("/api/v1/ingest/cameras/{camera_id}/frames/{sequence}")
    def frame_by_sequence(camera_id: str, sequence: int) -> Response:
        slot = gateway.get_frame(camera_id, sequence)
        if slot is None:
            return JSONResponse({"error": "frame_not_in_ring"}, status_code=404)
        gateway.metrics.record_delivery(age_ms=slot.ref.age_ms)
        return Response(
            content=_jpeg(slot.frame),
            media_type="image/jpeg",
            headers=_frame_headers(slot),
        )

    @router.get("/api/v1/ingest/frame")
    def frame_by_url(
        stream_url: str = Query(min_length=1, max_length=2048),
        max_age_ms: float | None = Query(default=None, ge=0),
    ) -> Response:
        entry = gateway.resolve(stream_url)
        if entry is None:
            return JSONResponse({"error": "unknown_stream"}, status_code=404)
        slot = entry.ring.latest()
        if slot is None:
            return JSONResponse({"error": "no_frame_yet"}, status_code=503)
        if max_age_ms is not None and slot.ref.age_ms > max_age_ms:
            gateway.metrics.count("consumer_rejections")
            return JSONResponse(
                {"error": "frame_too_old", "frame_age_ms": round(slot.ref.age_ms, 3)},
                status_code=425,
            )
        gateway.metrics.record_delivery(age_ms=slot.ref.age_ms)
        return Response(
            content=_jpeg(slot.frame),
            media_type="image/jpeg",
            headers=_frame_headers(slot),
        )

    @router.post("/api/v1/ingest/sample")
    def sample(payload: SampleRequest) -> JSONResponse:
        entry = gateway.resolve(payload.stream_url)
        if entry is None:
            return JSONResponse({"error": "unknown_stream"}, status_code=404)
        deadline = datetime.now(timezone.utc)
        lookback = timedelta(milliseconds=max(1, entry.ring.retention_ms))
        slots = entry.ring.window(deadline - lookback, deadline, payload.count)
        for slot in slots:
            gateway.metrics.record_delivery(age_ms=slot.ref.age_ms)
        frames = [
            {
                "ref": slot.ref.as_dict(),
                "jpeg_base64": base64.b64encode(_jpeg(slot.frame)).decode("ascii"),
            }
            for slot in slots
        ]
        return JSONResponse(
            {
                "camera_id": entry.camera_id,
                "frames": frames,
                "requested": payload.count,
                "returned": len(frames),
                "interval_ms": payload.interval_ms,
            }
        )

    @router.get("/api/v1/ingest/cameras/{camera_id}/window")
    def window(
        camera_id: str,
        start_utc: str = Query(min_length=10),
        end_utc: str = Query(min_length=10),
        frames: int = Query(default=8, ge=1, le=16),
    ) -> Response:
        try:
            start = datetime.fromisoformat(start_utc)
            end = datetime.fromisoformat(end_utc)
        except ValueError:
            return JSONResponse({"error": "invalid_window"}, status_code=400)
        slots = gateway.window(camera_id, start, end, frames)
        return {
            "camera_id": camera_id,
            "ready": bool(slots),
            "source_kind": "ring_buffer",
            "frames": [slot.ref.as_dict() for slot in slots],
        }

    @router.get("/metrics")
    def legacy_metrics() -> Response:
        return metrics()

    return router


def _latest_slot(gateway: FrameGateway, key: str) -> RingSlot | None:
    entry = gateway.resolve(key)
    return None if entry is None else entry.ring.latest()


def create_app(settings: IngestSettings | None = None) -> FastAPI:
    resolved = settings or IngestSettings.from_environ()
    gateway = get_gateway(resolved)
    if resolved.enabled and not gateway.running:
        gateway.start()
    app = FastAPI(title="Tarebar Ingest Gateway", version="1.0.0")
    app.include_router(create_router(gateway))
    return app


app = create_app()
