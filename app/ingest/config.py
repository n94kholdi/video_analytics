"""Environment-backed configuration for the ingest gateway.

Every value is config-driven so a weaker or stronger server uses a smaller or
larger profile, not a code fork. No camera count or FPS ceiling is hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

DEFAULT_FPS = 2.0
DEFAULT_RING_FRAMES = 4
DEFAULT_RING_BYTES_PER_CAMERA = 4 * 1024 * 1024
DEFAULT_RING_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_RETENTION_MS = 4000
DEFAULT_LIGHT_TTL_MS = 1500
DEFAULT_RECONNECT_SECONDS = 1.0
DEFAULT_RECONNECT_MAX_SECONDS = 30.0
DEFAULT_DECODE_BACKEND = "auto"
DEFAULT_GATEWAY_URL = "http://127.0.0.1:8030"
DEFAULT_MAX_CAMERAS = 400

VALID_BACKENDS = ("auto", "nvdec", "cpu", "synthetic")


def _flag(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _number(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _integer(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True, slots=True)
class IngestSettings:
    """Runtime configuration for the frame gateway and its consumers."""

    enabled: bool
    gateway_url: str
    decode_backend: str
    fps: float
    ring_frames: int
    ring_bytes_per_camera: int
    ring_total_bytes: int
    retention_ms: int
    light_ttl_ms: int
    reconnect_seconds: float
    reconnect_max_seconds: float
    max_cameras: int
    substream_suffix: str

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> "IngestSettings":
        environment = os.environ if environ is None else environ
        backend = (environment.get("VIDEO_ANALYTICS_INGEST_DECODE_BACKEND") or DEFAULT_DECODE_BACKEND)
        backend = backend.strip().lower()
        if backend not in VALID_BACKENDS:
            raise ValueError(
                f"ingest_decode_backend_invalid: {backend!r} not in {VALID_BACKENDS}"
            )
        ring_bytes = _integer(
            environment.get("VIDEO_ANALYTICS_INGEST_RING_BYTES_PER_CAMERA"),
            DEFAULT_RING_BYTES_PER_CAMERA,
        )
        total_bytes = _integer(
            environment.get("VIDEO_ANALYTICS_INGEST_RING_TOTAL_BYTES"),
            DEFAULT_RING_TOTAL_BYTES,
        )
        if ring_bytes > total_bytes:
            raise ValueError("ingest_ring_cap_invalid: per-camera cap exceeds total cap")
        return cls(
            enabled=_flag(environment.get("VIDEO_ANALYTICS_INGEST_ENABLED"), False),
            gateway_url=(
                environment.get("VIDEO_ANALYTICS_INGEST_GATEWAY_URL")
                # Legacy name kept for one release: it used to mean the gateway
                # base URL here and the minute-ingest endpoint in the publisher.
                or environment.get("VIDEO_ANALYTICS_INGEST_URL")
                or DEFAULT_GATEWAY_URL
            ).strip(),
            decode_backend=backend,
            fps=_number(
                environment.get("VIDEO_ANALYTICS_INGEST_FPS") or None, DEFAULT_FPS
            )
            or DEFAULT_FPS,
            ring_frames=_integer(
                environment.get("VIDEO_ANALYTICS_INGEST_RING_FRAMES"), DEFAULT_RING_FRAMES
            ),
            ring_bytes_per_camera=ring_bytes,
            ring_total_bytes=total_bytes,
            retention_ms=_integer(
                environment.get("VIDEO_ANALYTICS_INGEST_RETENTION_MS"), DEFAULT_RETENTION_MS
            ),
            light_ttl_ms=_integer(
                environment.get("VIDEO_ANALYTICS_INGEST_LIGHT_TTL_MS"), DEFAULT_LIGHT_TTL_MS
            ),
            reconnect_seconds=_number(
                environment.get("VIDEO_ANALYTICS_INGEST_RECONNECT_SECONDS"),
                DEFAULT_RECONNECT_SECONDS,
            )
            or DEFAULT_RECONNECT_SECONDS,
            reconnect_max_seconds=_number(
                environment.get("VIDEO_ANALYTICS_INGEST_RECONNECT_MAX_SECONDS"),
                DEFAULT_RECONNECT_MAX_SECONDS,
            )
            or DEFAULT_RECONNECT_MAX_SECONDS,
            max_cameras=_integer(
                environment.get("VIDEO_ANALYTICS_INGEST_MAX_CAMERAS"), DEFAULT_MAX_CAMERAS
            ),
            substream_suffix=(
                environment.get("VIDEO_ANALYTICS_INGEST_SUBSTREAM_SUFFIX") or ""
            ).strip(),
        )
