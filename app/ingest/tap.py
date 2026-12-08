"""Consumer side of the ingest gateway.

``HttpFrameTap`` is what another service (fruit, incident VLM, dashboard worker)
uses. It fetches a frame reference and the pixels for that reference. It never
constructs an RTSP URL and never calls ``cv2.VideoCapture``.

``LocalFrameTap`` is the in-process twin used by the light worker and tests. Both
implement the same protocol, so a consumer cannot tell which one it has.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from time import monotonic, sleep
from threading import Lock
from typing import Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np

from app.ingest.config import IngestSettings
from app.ingest.frame import FrameRef, frame_ref_from_payload
from app.ingest.gateway import FrameGateway


class TapError(RuntimeError):
    """The gateway could not serve a frame reference."""


class FrameTap(Protocol):
    available: bool

    def latest(
        self, key: str, *, max_age_ms: float | None = None
    ) -> tuple[FrameRef, np.ndarray] | None: ...

    def sample(
        self, key: str, *, count: int, interval_seconds: float
    ) -> list[tuple[FrameRef, np.ndarray]]: ...


@dataclass(slots=True)
class LocalFrameTap:
    gateway: FrameGateway
    available: bool = True

    def latest(
        self, key: str, *, max_age_ms: float | None = None
    ) -> tuple[FrameRef, np.ndarray] | None:
        return self.gateway.latest(key, max_age_ms=max_age_ms)

    def sample(
        self, key: str, *, count: int, interval_seconds: float
    ) -> list[tuple[FrameRef, np.ndarray]]:
        return _sample(self, key, count=count, interval_seconds=interval_seconds)

    def ensure(self, stream_url: str, **kwargs: object) -> str:
        return self.gateway.ensure(stream_url, **kwargs).camera_id  # type: ignore[arg-type]


Decoder = Callable[[bytes], np.ndarray | None]


def _decode_jpeg(payload: bytes) -> np.ndarray | None:
    buffer = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    return frame


def _sample(
    tap: FrameTap,
    key: str,
    *,
    count: int,
    interval_seconds: float,
) -> list[tuple[FrameRef, np.ndarray]]:
    """Collect at most ``count`` distinct frames from the ring.

    Sampling never opens a source. When the ring cannot supply a new sequence in
    time the result is shorter, and the caller sees the gap instead of a stall.
    """

    wanted = max(1, count)
    interval = max(0.0, interval_seconds)
    frames: list[tuple[FrameRef, np.ndarray]] = []
    last_sequence = -1
    deadline = monotonic() + max(1.0, wanted * interval + 2.0)
    while len(frames) < wanted and monotonic() < deadline:
        current = tap.latest(key)
        if current is None:
            sleep(min(0.05, max(0.01, interval)))
            continue
        ref, frame = current
        if ref.sequence != last_sequence:
            frames.append((ref, frame))
            last_sequence = ref.sequence
        if len(frames) >= wanted:
            break
        if interval:
            sleep(interval)
        else:
            break
    return frames


class HttpFrameTap:
    """Remote tap. One HTTP request for the ref, one for the pixels."""

    available = True

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 4.0,
        fetcher: Callable[[Request], tuple[int, dict[str, str], bytes]] | None = None,
        decoder: Decoder = _decode_jpeg,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._fetcher = fetcher or self._urlopen
        self._decoder = decoder
        self.last_error: str | None = None

    def _urlopen(self, request: Request) -> tuple[int, dict[str, str], bytes]:
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310 - fixed base
                return response.status, dict(response.headers), response.read()
        except HTTPError as exc:
            return exc.code, dict(exc.headers or {}), exc.read()
        except (URLError, OSError) as exc:
            raise TapError(f"gateway_unreachable: {exc}") from exc

    def _request(self, path: str, payload: dict[str, object] | None = None) -> tuple[int, dict[str, str], bytes]:
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers)
        return self._fetcher(request)

    def ensure(self, stream_url: str, *, camera_id: str | None = None, fps: float | None = None) -> str:
        status, _, body = self._request(
            "/api/v1/ingest/cameras",
            {"stream_url": stream_url, "camera_id": camera_id, "fps": fps},
        )
        if status not in (200, 201):
            raise TapError(f"gateway_refused: {status} {body[:200]!r}")
        try:
            return str(json.loads(body.decode("utf-8"))["camera_id"])
        except (KeyError, ValueError) as exc:
            raise TapError("gateway_bad_registration_response") from exc

    def latest(
        self, key: str, *, max_age_ms: float | None = None
    ) -> tuple[FrameRef, np.ndarray] | None:
        query = urlencode({"stream_url": key, "max_age_ms": max_age_ms} if max_age_ms else {"stream_url": key})
        status, headers, body = self._request(f"/api/v1/ingest/frame?{query}")
        if status == 404:
            self.ensure(key)
            status, headers, body = self._request(f"/api/v1/ingest/frame?{query}")
        if status == 425:
            return None
        if status != 200:
            return None
        frame = self._decoder(body)
        if frame is None:
            return None
        ref = _ref_from_headers(headers)
        return ref, frame

    def sample(
        self, key: str, *, count: int, interval_seconds: float
    ) -> list[tuple[FrameRef, np.ndarray]]:
        status, _, body = self._request(
            "/api/v1/ingest/sample",
            {
                "stream_url": key,
                "count": count,
                "interval_ms": int(interval_seconds * 1000),
            },
        )
        if status != 200:
            return []
        try:
            payload = json.loads(body.decode("utf-8"))
        except ValueError:
            return []
        frames: list[tuple[FrameRef, np.ndarray]] = []
        for item in payload.get("frames", []):
            try:
                ref = frame_ref_from_payload(item["ref"])
                frame = self._decoder(base64.b64decode(item["jpeg_base64"]))
            except (KeyError, ValueError):
                continue
            if frame is not None:
                frames.append((ref, frame))
        return frames

    def window(self, camera_id: str, start_utc: str, end_utc: str, frames: int) -> list[FrameRef]:
        query = urlencode({"start_utc": start_utc, "end_utc": end_utc, "frames": frames})
        status, _, body = self._request(
            f"/api/v1/ingest/cameras/{quote(camera_id)}/window?{query}"
        )
        if status != 200:
            return []
        try:
            payload = json.loads(body.decode("utf-8"))
            return [frame_ref_from_payload(item) for item in payload.get("frames", [])]
        except (ValueError, KeyError):
            return []


def _ref_from_headers(headers: dict[str, str]) -> FrameRef:
    lowered = {key.lower(): value for key, value in headers.items()}
    return FrameRef.create(
        camera_id=lowered.get("x-frame-camera-id", "unknown"),
        sequence=int(lowered.get("x-frame-sequence", "0")),
        width=int(lowered.get("x-frame-width", "0")) or 1,
        height=int(lowered.get("x-frame-height", "0")) or 1,
        nbytes=int(lowered.get("content-length", "1")),
        ttl_ms=int(lowered.get("x-frame-ttl-ms", "1")),
        decode_backend=lowered.get("x-frame-decode-backend", "unknown"),
        captured_at_utc=_parse_utc(lowered.get("x-frame-captured-at")),
        monotonic_ts=float(lowered.get("x-frame-monotonic-ts", monotonic())),
    )


def _parse_utc(value: str | None):
    from datetime import datetime, timezone

    if not value:
        return datetime.now(timezone.utc)
    return datetime.fromisoformat(value).astimezone(timezone.utc)


_TAP: FrameTap | None = None
_TAP_LOCK = Lock()
_TAP_SETTINGS: IngestSettings | None = None


def get_tap(settings: IngestSettings | None = None) -> FrameTap | None:
    """Return the configured tap, or None when the feature flag is off."""

    global _TAP, _TAP_SETTINGS
    resolved = settings or IngestSettings.from_environ()
    if not resolved.enabled:
        return None
    with _TAP_LOCK:
        if _TAP is None:
            _TAP = HttpFrameTap(resolved.gateway_url)
            _TAP_SETTINGS = resolved
        return _TAP


def set_tap(tap: FrameTap | None) -> None:
    """Test hook: install a tap (for example a LocalFrameTap) or clear it."""

    global _TAP, _TAP_SETTINGS
    with _TAP_LOCK:
        _TAP = tap
        _TAP_SETTINGS = None
