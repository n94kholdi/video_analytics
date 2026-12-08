"""Light-layer observation consumed by the rule engine.

The input is a value object, not a raw dictionary: light results cross the
boundary as typed measurements. The engine computes the crowding condition
(count, proximity) itself, so no model client owns a business threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Mapping, Sequence

from app.core.models import Event


@dataclass(frozen=True, slots=True)
class QueueObservation:
    """One queue region: current people and its optional overflow threshold."""

    queue_id: str
    people: int
    overflow: bool = False
    threshold: int | None = None

    def __post_init__(self) -> None:
        if not self.queue_id:
            raise ValueError("queue_id must not be empty")
        if self.people < 0:
            raise ValueError("queue people must be >= 0")
        if self.threshold is not None and self.threshold < 1:
            raise ValueError("queue threshold must be >= 1")


@dataclass(frozen=True, slots=True)
class LightObservation:
    """One light pass for one camera.

    ``foot_points`` are image-space person foot points used for the proximity
    rule. ``zones`` lists restricted zones with a confirmed intrusion in this
    pass. ``anomaly`` is a boolean flag produced by the anomaly model.
    """

    camera_id: str
    site_id: str
    captured_at_utc: datetime
    monotonic_ts: float
    frame_width: int
    frame_height: int
    people_count: int
    foot_points: tuple[tuple[float, float], ...] = ()
    queues: tuple[QueueObservation, ...] = ()
    zones: tuple[str, ...] = ()
    anomaly: bool = False
    events: tuple[Event, ...] = ()
    frame_index: int = 0
    frame_uri: str | None = None
    roi_id: str = "roi:full-frame"

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id must not be empty")
        if not self.site_id:
            raise ValueError("site_id must not be empty")
        if self.captured_at_utc.tzinfo is None:
            raise ValueError("captured_at_utc must be timezone-aware")
        if self.monotonic_ts < 0 or not math.isfinite(self.monotonic_ts):
            raise ValueError("monotonic_ts must be finite and >= 0")
        if self.frame_width < 1 or self.frame_height < 1:
            raise ValueError("frame size must be >= 1x1")
        if self.people_count < 0:
            raise ValueError("people_count must be >= 0")
        object.__setattr__(self, "captured_at_utc", self.captured_at_utc.astimezone(timezone.utc))

    @property
    def frame_diagonal(self) -> float:
        return math.hypot(self.frame_width, self.frame_height)


def proximity_ratio(
    foot_points: Sequence[tuple[float, float]],
    frame_width: int,
    frame_height: int,
    distance_ratio: float,
) -> float:
    """Fraction of person pairs closer than ``distance_ratio x diagonal``.

    Bounded by the observation size: the light layer caps people per frame, and
    a pair count above ``_MAX_PAIRS`` returns the threshold-neutral 0.0 rather
    than doing unbounded work in the trigger path.
    """

    points = tuple(foot_points)
    if len(points) < 2:
        return 0.0
    pairs = len(points) * (len(points) - 1) // 2
    if pairs > _MAX_PAIRS:
        return 0.0
    diagonal = math.hypot(frame_width, frame_height)
    close_distance = max(0.0, distance_ratio) * diagonal
    close = 0
    for index, (x1, y1) in enumerate(points):
        for x2, y2 in points[index + 1 :]:
            if math.hypot(x2 - x1, y2 - y1) <= close_distance:
                close += 1
    return close / pairs


_MAX_PAIRS = 4096


def observation_from_metrics(
    metrics: Mapping[str, Any],
    *,
    camera_id: str,
    site_id: str,
    captured_at_utc: datetime | None = None,
    monotonic_ts: float = 0.0,
    events: Sequence[Event] = (),
    frame_width: int = 1920,
    frame_height: int = 1080,
) -> LightObservation:
    """Adapter from the existing light metrics mapping to the typed observation.

    This is the only place that reads a mapping, so the rule engine never
    depends on the shape of ``management`` metrics dictionaries.
    """

    now = captured_at_utc or datetime.now(timezone.utc)
    people = metrics.get("current_people")
    people_count = int(people) if isinstance(people, int) and not isinstance(people, bool) else 0
    queues = tuple(_queue_observations(metrics.get("queue_details")))
    points = tuple(_points(metrics.get("foot_points")))
    zones = tuple(
        str(event.zone_id)
        for event in events
        if event.event_type.endswith("_confirmed") and event.zone_id
    )
    anomaly = metrics.get("anomaly") is True
    return LightObservation(
        camera_id=camera_id,
        site_id=site_id,
        captured_at_utc=now,
        monotonic_ts=max(0.0, float(monotonic_ts)),
        frame_width=max(1, int(frame_width)),
        frame_height=max(1, int(frame_height)),
        people_count=max(0, people_count),
        foot_points=points,
        queues=queues,
        zones=zones,
        anomaly=anomaly,
        events=tuple(events),
    )


def _queue_observations(raw: Any) -> list[QueueObservation]:
    if not isinstance(raw, Mapping):
        return []
    result: list[QueueObservation] = []
    for queue_id, value in raw.items():
        if not isinstance(value, Mapping):
            continue
        people = value.get("people")
        if not isinstance(people, int) or isinstance(people, bool):
            continue
        threshold = value.get("overflow_threshold")
        result.append(
            QueueObservation(
                queue_id=str(queue_id),
                people=max(0, people),
                overflow=value.get("overflow") is True,
                threshold=threshold if isinstance(threshold, int) and threshold > 0 else None,
            )
        )
    return result


def _points(raw: Any) -> list[tuple[float, float]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    points: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            try:
                points.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError):
                continue
    return points
