"""Feature-flagged bridge between legacy RTSP consumers and the gateway.

Three consumers used to open their own RTSP session:

* fleet light worker (``app.fleet.worker`` -> ``CameraWorker`` capture),
* incident VLM sampling (``app.insights.service.extract_stream_frames``),
* fruit/still capture (``app.api.frames.grab_stream_frame``).

With ``VIDEO_ANALYTICS_INGEST_ENABLED=true`` each of them calls this module and
receives a frame that already exists in the gateway ring. With the flag false
every helper returns ``None`` and the caller keeps its previous code path, which
is the rollback.
"""

from __future__ import annotations

from time import monotonic, sleep
from typing import TYPE_CHECKING, Callable

import numpy as np

from app.ingest.config import IngestSettings
from app.ingest.frame import FrameRef
from app.ingest.tap import FrameTap, LocalFrameTap, TapError, get_tap

if TYPE_CHECKING:
    from app.fleet.settings import FleetSettings

DEFAULT_MAX_AGE_MS = 2000.0


def ingest_enabled(settings: IngestSettings | None = None) -> bool:
    return (settings or IngestSettings.from_environ()).enabled


def active_tap(settings: IngestSettings | None = None) -> FrameTap | None:
    return get_tap(settings)


def _ensure(tap: FrameTap, stream_url: str, camera_id: str | None = None) -> str:
    ensure = getattr(tap, "ensure", None)
    if ensure is None:
        return camera_id or stream_url
    return ensure(stream_url, camera_id=camera_id)


def fetch_frame(
    stream_url: str,
    *,
    camera_id: str | None = None,
    max_age_ms: float | None = DEFAULT_MAX_AGE_MS,
    tap: FrameTap | None = None,
) -> tuple[FrameRef, np.ndarray] | None:
    """Latest frame ref from the gateway, or None when the gate is disabled."""

    source = tap or active_tap()
    if source is None:
        return None
    key = camera_id
    if key is None:
        try:
            key = _ensure(source, stream_url)
        except TapError:
            return None
    try:
        return source.latest(key, max_age_ms=max_age_ms)
    except TapError:
        return None


def sample_frames(
    stream_url: str,
    *,
    count: int = 8,
    interval_seconds: float = 0.75,
    camera_id: str | None = None,
    tap: FrameTap | None = None,
) -> list[tuple[FrameRef, np.ndarray]] | None:
    """A short frame window from the ring, or None when the gate is disabled."""

    source = tap or active_tap()
    if source is None:
        return None
    key = camera_id
    if key is None:
        try:
            key = _ensure(source, stream_url)
        except TapError:
            return []
    try:
        return source.sample(key, count=count, interval_seconds=interval_seconds)
    except TapError:
        return []


def evidence_window(
    camera_id: str, start_utc, end_utc, frames: int
) -> list[FrameRef]:
    """Refs for a trigger evidence window. Empty when the ring has no coverage."""

    source = active_tap()
    window = getattr(source, "window", None) if source is not None else None
    if window is None:
        return []
    return window(camera_id, start_utc.isoformat(), end_utc.isoformat(), frames)


class RingCapture:
    """cv2.VideoCapture-shaped reader backed by the gateway ring.

    ``CameraWorker`` already accepts a capture factory, so the light path needs
    no change in its loop: it grabs and reads, but the pixels come from the ring
    and no RTSP handshake happens here.
    """

    def __init__(
        self,
        stream_url: str,
        tap: FrameTap,
        *,
        max_age_ms: float = DEFAULT_MAX_AGE_MS,
        wait_seconds: float = 3.0,
        sleeper=sleep,
        clock=monotonic,
    ) -> None:
        self.stream_url = stream_url
        self.tap = tap
        self.max_age_ms = max_age_ms
        self.wait_seconds = wait_seconds
        self._closed = False
        self.last_error: str | None = None
        try:
            self._key = _ensure(tap, stream_url)
        except TapError as exc:
            self._closed = True
            self._key = ""
            self.last_error = f"gateway_unavailable: {exc}"
        self._sleeper = sleeper
        self._clock = clock

    def isOpened(self) -> bool:  # noqa: N802 - cv2 compatibility
        return not self._closed

    def grab(self) -> bool:  # noqa: N802 - cv2 compatibility
        return not self._closed

    def read(self) -> tuple[bool, np.ndarray | None]:  # noqa: N802
        deadline = self._clock() + self.wait_seconds
        while not self._closed and self._clock() < deadline:
            try:
                current = self.tap.latest(self._key, max_age_ms=self.max_age_ms)
            except TapError as exc:
                self.last_error = f"gateway_unavailable: {exc}"
                return False, None
            if current is not None:
                return True, current[1]
            self._sleeper(0.02)
        return False, None

    def release(self) -> None:  # noqa: N802 - cv2 compatibility
        self._closed = True

    def get(self, prop: int) -> float:  # noqa: N802
        return 0.0


def fleet_capture_factory(
    settings: IngestSettings | None = None,
    *,
    fleet_settings: "FleetSettings | None" = None,
) -> Callable[[str], object]:
    """Factory for ``CameraWorker``. Legacy ``open_capture`` when disabled."""

    from app.fleet.worker import open_capture

    resolved = settings or IngestSettings.from_environ()
    tap = get_tap(resolved)
    if tap is None:
        return open_capture
    max_age = max(
        DEFAULT_MAX_AGE_MS,
        (fleet_settings.interval_seconds * 1000.0) if fleet_settings else 0.0,
    )

    def factory(stream_url: str) -> RingCapture:
        return RingCapture(stream_url, tap, max_age_ms=max_age)

    return factory


def local_tap(gateway) -> LocalFrameTap:
    """In-process tap for the gateway's own service and tests."""

    return LocalFrameTap(gateway)
