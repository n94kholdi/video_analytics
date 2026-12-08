"""Ingest metrics: frame age, decode errors, drops, reconnect, ring memory.

Every number the S7 gate needs is exposed here and rendered as Prometheus text.
Labels are bounded: one series per configured camera, no per-frame labels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Iterable

AGE_SAMPLE_LIMIT = 8192
TERMINAL = 50.0


def percentile(samples: Iterable[float], fraction: float) -> float:
    values = sorted(samples)
    if not values:
        return 0.0
    if fraction <= 0:
        return values[0]
    if fraction >= 1:
        return values[-1]
    index = min(len(values) - 1, max(0, int(fraction * (len(values) - 1) + 0.5)))
    return values[index]


@dataclass(slots=True)
class AgeWindow:
    """Bounded rolling window of delivered frame ages in milliseconds."""

    limit: int = AGE_SAMPLE_LIMIT
    _samples: deque[float] = field(default_factory=lambda: deque(maxlen=AGE_SAMPLE_LIMIT))

    def __post_init__(self) -> None:
        self._samples = deque(self._samples, maxlen=self.limit)

    def add(self, age_ms: float) -> None:
        self._samples.append(max(0.0, age_ms))

    def add_many(self, ages: Iterable[float]) -> None:
        for age in ages:
            self.add(age)

    def __len__(self) -> int:
        return len(self._samples)

    def percentiles(self) -> dict[str, float]:
        if not self._samples:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "p50": round(percentile(self._samples, 0.50), 3),
            "p95": round(percentile(self._samples, 0.95), 3),
            "p99": round(percentile(self._samples, 0.99), 3),
            "max": round(max(self._samples), 3),
        }

    def values(self) -> list[float]:
        return list(self._samples)


@dataclass(slots=True)
class IngestCounters:
    frames_decoded: int = 0
    frames_delivered: int = 0
    frames_dropped: int = 0
    frames_stale: int = 0
    decode_errors: int = 0
    reconnects: int = 0
    open_failures: int = 0
    consumer_rejections: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "frames_decoded": self.frames_decoded,
            "frames_delivered": self.frames_delivered,
            "frames_dropped": self.frames_dropped,
            "frames_stale": self.frames_stale,
            "decode_errors": self.decode_errors,
            "reconnects": self.reconnects,
            "open_failures": self.open_failures,
            "consumer_rejections": self.consumer_rejections,
        }


class IngestMetrics:
    """Aggregate metrics for one gateway process."""

    def __init__(self, *, age_limit: int = AGE_SAMPLE_LIMIT) -> None:
        self.counters = IngestCounters()
        self.age = AgeWindow(limit=age_limit)
        self._lock = Lock()
        self.started = monotonic()

    def record_delivery(self, *, age_ms: float) -> None:
        """A consumer read a frame reference; this is the age the gate checks."""

        with self._lock:
            self.counters.frames_delivered += 1
            self.age.add(age_ms)

    def count(self, name: str, amount: int = 1) -> None:
        with self._lock:
            setattr(self.counters, name, getattr(self.counters, name) + amount)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            counters = self.counters.as_dict()
            ages = self.age.percentiles()
            samples = len(self.age)
        return {
            "uptime_seconds": round(monotonic() - self.started, 3),
            "counters": counters,
            "frame_age_ms": ages,
            "frame_age_samples": samples,
            "terminal_status": _terminal_status(ages),
        }


def _terminal_status(ages: dict[str, float]) -> str:
    if ages.get("p95", 0.0) >= TERMINAL:
        return "degraded"
    return "healthy"


def render_prometheus(
    *,
    metrics: dict[str, object],
    cameras: list[dict[str, object]],
    memory: dict[str, object],
    backend: str,
    backend_available: bool,
    profile: str,
) -> str:
    """Prometheus text exposition. One camera label per configured stream."""

    lines = [
        "# HELP ingest_frame_age_ms Delivered frame age in milliseconds.",
        "# TYPE ingest_frame_age_ms gauge",
    ]
    ages = metrics.get("frame_age_ms") or {}
    for key, value in ages.items():
        lines.append(f'ingest_frame_age_ms{{quantile="{key}"}} {value}')
    counters = metrics.get("counters") or {}
    for name, value in counters.items():
        lines.append(f"# TYPE ingest_{name}_total counter")
        lines.append(f"ingest_{name}_total {value}")
    lines.extend(
        [
            "# TYPE ingest_cameras gauge",
            f"ingest_cameras {len(cameras)}",
            "# TYPE ingest_backend_available gauge",
            f'ingest_backend_available{{backend="{backend}"}} {1 if backend_available else 0}',
            "# TYPE ingest_profile_info gauge",
            f'ingest_profile_info{{profile="{profile}"}} 1',
            "# TYPE ingest_ring_bytes gauge",
            f'ingest_ring_bytes{{kind="used"}} {memory.get("used_bytes", 0)}',
            f'ingest_ring_bytes{{kind="allocated"}} {memory.get("allocated_bytes", 0)}',
            f'ingest_ring_bytes{{kind="cap"}} {memory.get("cap_bytes", 0)}',
        ]
    )
    for camera in cameras:
        camera_id = camera.get("camera_id", "")
        labels = f'camera_id="{camera_id}"'
        lines.append(f"ingest_camera_connected{{{labels}}} {1 if camera.get('connected') else 0}")
        lines.append(f"ingest_camera_state{{{labels}}} {camera.get('state_value', 0)}")
        lines.append(
            f"ingest_camera_frame_age_ms{{{labels}}} {camera.get('frame_age_ms', 0.0)}"
        )
        lines.append(
            f"ingest_camera_decode_errors_total{{{labels}}} {camera.get('decode_errors', 0)}"
        )
        lines.append(
            f"ingest_camera_reconnects_total{{{labels}}} {camera.get('reconnects', 0)}"
        )
        lines.append(f"ingest_camera_ring_depth{{{labels}}} {camera.get('ring_depth', 0)}")
        lines.append(
            f"ingest_camera_ring_dropped_total{{{labels}}} {camera.get('ring_dropped', 0)}"
        )
    return "\n".join(lines) + "\n"
