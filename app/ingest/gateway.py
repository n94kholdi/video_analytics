"""Frame gateway: the only RTSP consumer.

One worker thread per camera owns the RTSP session and writes decoded frames into
a byte-capped ring buffer. Light, incident, and fruit consumers ask the gateway
for a frame reference (in process, or over HTTP from another service).

Feature flag: ``VIDEO_ANALYTICS_INGEST_ENABLED``. When it is false the gateway is
never started and the legacy per-consumer capture path is used unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from threading import Event, Lock, Thread
from time import monotonic, sleep
from typing import Callable

import numpy as np

from app.ingest.config import IngestSettings
from app.ingest.decode import (
    BackendReport,
    DecodeError,
    Decoder,
    open_decoder,
    probe_backends,
    resolve_backend,
)
from app.ingest.frame import FrameRef
from app.ingest.metrics import IngestMetrics
from app.ingest.ring import FrameRing, RingSlot

STATE_VALUES = {
    "starting": 0,
    "connecting": 1,
    "running": 2,
    "reconnect": 3,
    "open": 4,
    "refused": 5,
    "stopped": 6,
}

MIN_CAMERA_BYTES = 64 * 1024
MAX_CONSECUTIVE_FAILURES = 5


class GatewayError(RuntimeError):
    """Raised when the gateway refuses a camera or a read."""

    def __init__(self, message: str, *, reason: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


@dataclass(slots=True)
class CameraEntry:
    camera_id: str
    stream_url: str
    fps: float
    ring: FrameRing
    sequence: int = 0
    state: str = "starting"
    connected: bool = False
    decode_errors: int = 0
    reconnects: int = 0
    consecutive_failures: int = 0
    last_frame_monotonic: float | None = None
    last_error: str | None = None
    backend: str = "unknown"
    fallback_reason: str | None = None
    synthetic: bool = False
    reserved_bytes: int = 0
    thread: Thread | None = None
    stop: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)

    @property
    def state_value(self) -> int:
        return STATE_VALUES.get(self.state, 0)

    def payload(self) -> dict[str, object]:
        last = self.ring.latest_ref()
        age = None if last is None else round(last.age_ms, 3)
        snapshot = self.ring.snapshot()
        return {
            "camera_id": self.camera_id,
            "stream_url": self.stream_url,
            "state": self.state,
            "state_value": self.state_value,
            "connected": self.connected,
            "fps": self.fps,
            "backend": self.backend,
            "fallback_reason": self.fallback_reason,
            "synthetic": self.synthetic,
            "sequence": self.sequence,
            "frame_age_ms": age if age is not None else 0.0,
            "decode_errors": self.decode_errors,
            "reconnects": self.reconnects,
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
            "ring_depth": snapshot["depth"],
            "ring_dropped": snapshot["dropped_oldest"],
            "ring_used_bytes": snapshot["used_bytes"],
            "ring_cap_bytes": self.ring.max_bytes,
            "last_captured_at_utc": (
                None if last is None else last.captured_at_utc.isoformat()
            ),
        }


class CameraIngest:
    """Owns one decoder and one ring buffer for one camera."""

    def __init__(
        self,
        entry: CameraEntry,
        *,
        settings: IngestSettings,
        metrics: IngestMetrics,
        decoder_factory: Callable[[str, str], tuple[Decoder, str | None]] | None = None,
        backend_report: dict[str, BackendReport] | None = None,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], None] = sleep,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        self.entry = entry
        self.settings = settings
        self.metrics = metrics
        self._decoder_factory = decoder_factory
        self._backend_report = backend_report
        self._clock = clock
        self._sleep = sleeper
        self._open_decoder: Callable[[str, str], tuple[Decoder, str | None]] = (
            decoder_factory or self._default_decoder
        )
        if jitter is None:
            import random

            rng = random.Random(entry.camera_id)
            self._jitter = lambda: 0.9 + 0.2 * rng.random()  # noqa: E731
        else:
            self._jitter = jitter

    def _default_decoder(self, url: str, backend: str) -> tuple[Decoder, str | None]:
        return open_decoder(
            url,
            backend=backend,
            max_width=None,
            report=self._backend_report,
        )

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        entry = self.entry
        if entry.thread is not None and entry.thread.is_alive():
            return
        entry.stop.clear()
        entry.thread = Thread(
            target=self.run, name=f"ingest-{entry.camera_id}", daemon=True
        )
        entry.thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self.entry.stop.set()
        thread = self.entry.thread
        if thread is not None:
            thread.join(timeout=timeout)

    def run(self) -> None:
        entry = self.entry
        interval = 1.0 / max(0.01, entry.fps)
        decoder: Decoder | None = None
        next_tick = self._clock()
        try:
            while not entry.stop.is_set():
                if decoder is None:
                    entry.state = "connecting"
                    try:
                        decoder, fallback = self._open_decoder(
                            entry.stream_url, self.settings.decode_backend
                        )
                    except (DecodeError, OSError) as exc:
                        self._on_failure(str(exc), opened=False)
                        self._backoff()
                        continue
                    entry.backend = decoder.backend
                    entry.fallback_reason = fallback
                    entry.synthetic = decoder.backend == "synthetic"
                    entry.connected = True
                    entry.state = "running"
                    entry.last_error = None
                    if entry.reconnects:
                        self.metrics.count("reconnects")
                    next_tick = self._clock()

                remaining = next_tick - self._clock()
                if remaining > 0:
                    if entry.stop.wait(min(remaining, 0.05)):
                        break
                    continue

                frame = decoder.read()
                if frame is None:
                    entry.decode_errors += 1
                    self.metrics.count("decode_errors")
                    detail = getattr(decoder, "error_detail", lambda: "")()
                    decoder.release()
                    decoder = None
                    entry.connected = False
                    self._on_failure(
                        "decode returned no frame" + (f": {detail}" if detail else ""),
                        opened=True,
                    )
                    self._backoff()
                    continue

                self._publish(frame, decoder.backend)
                entry.consecutive_failures = 0
                next_tick += interval
                drift = self._clock() - next_tick
                if drift > interval:
                    # Do not accumulate a backlog: re-anchor the schedule.
                    next_tick = self._clock()
                    missed = max(1, int(drift / interval))
                    self.metrics.count("frames_dropped", missed)
                    entry.ring.count_dropped(missed)
        finally:
            if decoder is not None:
                decoder.release()
            entry.connected = False
            entry.state = "stopped"

    def _publish(self, frame: np.ndarray, backend: str) -> None:
        entry = self.entry
        now = self._clock()
        with entry.lock:
            entry.sequence += 1
            sequence = entry.sequence
        height, width = frame.shape[:2]
        ref = FrameRef.create(
            camera_id=entry.camera_id,
            sequence=sequence,
            width=width,
            height=height,
            nbytes=int(frame.nbytes),
            ttl_ms=self.settings.retention_ms,
            decode_backend=backend,
            captured_at_utc=datetime.now(timezone.utc),
            monotonic_ts=now,
        )
        stored = entry.ring.push(frame, ref, now_monotonic=now)
        entry.last_frame_monotonic = now
        if not stored:
            self.metrics.count("frames_stale")
            return
        self.metrics.count("frames_decoded")

    def _on_failure(self, message: str, *, opened: bool) -> None:
        entry = self.entry
        entry.last_error = message
        entry.connected = False
        entry.consecutive_failures += 1
        if not opened:
            self.metrics.count("open_failures")
        if entry.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            entry.state = "open"
        else:
            entry.state = "reconnect"
        if opened or entry.consecutive_failures > 1:
            entry.reconnects += 1

    def _backoff(self) -> None:
        entry = self.entry
        exponent = max(0, entry.consecutive_failures - 1)
        delay = min(
            self.settings.reconnect_max_seconds,
            self.settings.reconnect_seconds * (2**exponent),
        )
        entry.stop.wait(delay * self._jitter())


class FrameGateway:
    """Registry of camera ingests plus the shared memory budget."""

    def __init__(
        self,
        settings: IngestSettings | None = None,
        *,
        metrics: IngestMetrics | None = None,
        decoder_factory: Callable[[str, str], tuple[Decoder, str | None]] | None = None,
        backend_report: dict[str, BackendReport] | None = None,
        started: bool = False,
    ) -> None:
        self.settings = settings or IngestSettings.from_environ()
        self.metrics = metrics or IngestMetrics()
        self.backend_report = backend_report or probe_backends()
        self._decoder_factory = decoder_factory
        self._cameras: dict[str, CameraEntry] = {}
        self._by_url: dict[str, str] = {}
        self._lock = Lock()
        self._running = False
        self.started_at = monotonic()
        self.refusals: list[dict[str, object]] = []
        self._resolved_backend, self._fallback_reason = resolve_backend(
            self.settings.decode_backend, report=self.backend_report
        )
        if started:
            self.start()

    # -- registration -----------------------------------------------------
    @property
    def backend(self) -> str:
        return self._resolved_backend

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    def _camera_id_for(self, stream_url: str) -> str:
        tail = stream_url.rstrip("/").rsplit("/", 1)[-1] or "camera"
        tail = tail.split("?", 1)[0][:64] or "camera"
        digest = hashlib.sha1(stream_url.encode("utf-8")).hexdigest()[:8]
        return f"{tail}-{digest}"

    def _allocated_bytes(self) -> int:
        """Reserved ring budget. Admission must not wait for the first frame."""

        return sum(entry.reserved_bytes for entry in self._cameras.values())

    def register(
        self,
        stream_url: str,
        *,
        camera_id: str | None = None,
        fps: float | None = None,
    ) -> CameraEntry:
        """Admit a camera. Refuses with a reason when a cap is exhausted."""

        stream_url = (stream_url or "").strip()
        if not stream_url:
            raise GatewayError("empty stream url", reason="invalid_url", status_code=400)
        with self._lock:
            existing_id = self._by_url.get(stream_url)
            if existing_id is not None:
                return self._cameras[existing_id]
            if len(self._cameras) >= self.settings.max_cameras:
                self._refuse(camera_id or stream_url, "max_cameras")
                raise GatewayError(
                    "camera cap reached", reason="max_cameras", status_code=429
                )
            allowance = min(
                self.settings.ring_bytes_per_camera,
                max(0, self.settings.ring_total_bytes - self._allocated_bytes()),
            )
            if allowance < MIN_CAMERA_BYTES:
                self._refuse(camera_id or stream_url, "memory_budget")
                raise GatewayError(
                    "ring memory budget exhausted",
                    reason="memory_budget",
                    status_code=429,
                )
            resolved_id = camera_id or self._camera_id_for(stream_url)
            if resolved_id in self._cameras:
                resolved_id = f"{resolved_id}-{hashlib.sha1(stream_url.encode()).hexdigest()[:4]}"
            ring = FrameRing(
                resolved_id,
                max_frames=self.settings.ring_frames,
                max_bytes=allowance,
                retention_ms=self.settings.retention_ms,
            )
            entry = CameraEntry(
                camera_id=resolved_id,
                stream_url=stream_url,
                fps=float(fps or self.settings.fps),
                ring=ring,
                reserved_bytes=allowance,
            )
            self._cameras[resolved_id] = entry
            self._by_url[stream_url] = resolved_id
        if self._running:
            self._ingest(entry).start()
        return entry

    def _refuse(self, camera: str, reason: str) -> None:
        self.refusals.append({"camera": camera, "reason": reason, "at": monotonic()})
        if len(self.refusals) > 1000:
            del self.refusals[:500]

    def _ingest(self, entry: CameraEntry) -> CameraIngest:
        return CameraIngest(
            entry,
            settings=self.settings,
            metrics=self.metrics,
            decoder_factory=self._decoder_factory,
            backend_report=self.backend_report,
        )

    def unregister(self, camera_id: str) -> bool:
        with self._lock:
            entry = self._cameras.pop(camera_id, None)
            if entry is None:
                return False
            self._by_url.pop(entry.stream_url, None)
        self._ingest(entry).stop()
        return True

    def resolve(self, key: str) -> CameraEntry | None:
        with self._lock:
            entry = self._cameras.get(key)
            if entry is not None:
                return entry
            camera_id = self._by_url.get(key)
            return None if camera_id is None else self._cameras.get(camera_id)

    def ensure(self, stream_url: str, **kwargs: object) -> CameraEntry:
        entry = self.resolve(stream_url)
        if entry is not None:
            return entry
        return self.register(stream_url, **kwargs)  # type: ignore[arg-type]

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        self._running = True
        with self._lock:
            entries = list(self._cameras.values())
        for entry in entries:
            self._ingest(entry).start()

    def stop(self) -> None:
        self._running = False
        with self._lock:
            entries = list(self._cameras.values())
        for entry in entries:
            self._ingest(entry).stop()

    @property
    def running(self) -> bool:
        return self._running

    # -- read path --------------------------------------------------------
    def latest(
        self, key: str, *, max_age_ms: float | None = None
    ) -> tuple[FrameRef, np.ndarray] | None:
        """Return the newest frame for a consumer. Counts the delivery."""

        entry = self.resolve(key)
        if entry is None:
            return None
        slot: RingSlot | None = entry.ring.latest()
        if slot is None:
            return None
        age = slot.ref.age_ms
        if max_age_ms is not None and age > max_age_ms:
            self.metrics.count("consumer_rejections")
            return None
        self.metrics.record_delivery(age_ms=age)
        return slot.ref, slot.frame

    def get_frame(self, key: str, sequence: int) -> RingSlot | None:
        entry = self.resolve(key)
        return None if entry is None else entry.ring.get(sequence)

    def window(
        self, key: str, start_utc: datetime, end_utc: datetime, frames: int
    ) -> list[RingSlot]:
        entry = self.resolve(key)
        return [] if entry is None else entry.ring.window(start_utc, end_utc, frames)

    # -- reporting --------------------------------------------------------
    def memory(self) -> dict[str, object]:
        used = 0
        allocated = 0
        for entry in self._cameras.values():
            snapshot = entry.ring.snapshot()
            used += int(snapshot["used_bytes"])  # type: ignore[arg-type]
            allocated += int(snapshot["allocated_bytes"])  # type: ignore[arg-type]
        return {
            "used_bytes": used,
            "allocated_bytes": allocated,
            "reserved_bytes": self._allocated_bytes(),
            "cap_bytes": self.settings.ring_total_bytes,
        }

    def cameras(self) -> list[dict[str, object]]:
        with self._lock:
            entries = list(self._cameras.values())
        return [entry.payload() for entry in entries]

    def metrics_snapshot(self) -> dict[str, object]:
        return self.metrics.snapshot()

    def status(self) -> dict[str, object]:
        cameras = self.cameras()
        ages = self.metrics.snapshot()
        active_backends = {
            str(camera["backend"]) for camera in cameras if camera["backend"] != "unknown"
        }
        if len(active_backends) == 1:
            active_backend = next(iter(active_backends))
        elif active_backends:
            active_backend = "mixed"
        else:
            active_backend = self._resolved_backend
        cpu_in_use = "cpu" in active_backends or (
            not active_backends and self._resolved_backend == "cpu"
        )
        return {
            "enabled": self.settings.enabled,
            "running": self._running,
            "upload_only": False,
            "camera_count": len(cameras),
            "max_cameras": self.settings.max_cameras,
            "fps": self.settings.fps,
            "decode": {
                "requested": self.settings.decode_backend,
                "active": active_backend,
                "process_backend": self._resolved_backend,
                "fallback_reason": self._fallback_reason,
                "backends": {
                    name: report.as_dict()
                    for name, report in self.backend_report.items()
                },
                "capacity_warning": (
                    "CPU decode is the measured fallback; NVDEC is not in use. "
                    "Expect a much lower stream ceiling. See ADR-007."
                    if cpu_in_use
                    else None
                ),
            },
            "synthetic_streams": sum(1 for camera in cameras if camera["synthetic"]),
            "ring": self.memory(),
            "frame_age_ms": ages["frame_age_ms"],
            "counters": ages["counters"],
            "terminal_status": ages["terminal_status"],
            "refusals": len(self.refusals),
            "uptime_seconds": round(monotonic() - self.started_at, 3),
            "cameras": cameras,
        }

    def prometheus(self, *, profile: str = "unknown") -> str:
        from app.ingest.metrics import render_prometheus

        return render_prometheus(
            metrics=self.metrics_snapshot(),
            cameras=self.cameras(),
            memory=self.memory(),
            backend=self._resolved_backend,
            backend_available=self.backend_report.get(
                self._resolved_backend
            ) is not None
            and self.backend_report[self._resolved_backend].available,
            profile=profile,
        )


_GATEWAY: FrameGateway | None = None
_GATEWAY_LOCK = Lock()


def get_gateway(settings: IngestSettings | None = None) -> FrameGateway:
    """Process-wide gateway. One RTSP consumer per camera, not per request."""

    global _GATEWAY
    with _GATEWAY_LOCK:
        if _GATEWAY is None:
            _GATEWAY = FrameGateway(settings)
        return _GATEWAY


def reset_gateway() -> None:
    global _GATEWAY
    with _GATEWAY_LOCK:
        gateway = _GATEWAY
        _GATEWAY = None
    if gateway is not None:
        gateway.stop()
