"""Fixture builder for queue tests and load scripts.

Builds a valid ``QueueEnvelope`` from the S1 contract. It never bypasses
validation, so a broken fixture fails loudly instead of teaching the queue a
fake message shape.
"""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Callable, Mapping
from uuid import uuid4

from app.contracts.base import ROI_FULL_FRAME, SCHEMA_VERSION, MessageMeta
from app.contracts.schemas import FrameEnvelope, QueueEnvelope, QueueName
from app.queue.specs import QueueSpec, default_specs


def make_envelope(
    queue: QueueName,
    *,
    specs: Mapping[QueueName, QueueSpec] | None = None,
    clock: Callable[[], float] = time.time,
    ttl_ms: int | None = None,
    enqueued_at_utc: datetime | None = None,
    camera_id: str = "camera-1",
    site_id: str = "site-1",
    dedupe_key: str | None = None,
    attempt: int = 0,
    message_id: str | None = None,
    frame_index: int = 0,
) -> QueueEnvelope:
    spec = (default_specs() if specs is None else specs)[queue]
    ttl = spec.ttl_ms if ttl_ms is None else ttl_ms
    enqueued_at = enqueued_at_utc or datetime.fromtimestamp(clock(), timezone.utc)
    meta = MessageMeta(
        schema_version=SCHEMA_VERSION,
        message_id=message_id or str(uuid4()),
        trace_id=f"trace-{uuid4().hex}",
        camera_id=camera_id,
        site_id=site_id,
        captured_at_utc=enqueued_at,
        monotonic_ts=float(clock()),
        ttl_ms=ttl,
        priority=spec.priority,
        roi_id=ROI_FULL_FRAME,
    )
    payload = FrameEnvelope(
        meta=meta,
        frame_index=frame_index,
        width=640,
        height=480,
        pixel_format="bgr24",
        frame_age_ms=0.0,
        frame_uri=None,
    )
    return QueueEnvelope(
        meta=meta,
        queue=queue,
        payload_kind="frame",
        payload=payload,
        enqueued_at_utc=enqueued_at,
        attempt=attempt,
        max_attempts=spec.max_attempts,
        dedupe_key=dedupe_key,
        drop_policy=spec.drop_policy,
    )


class FakeClock:
    """Controllable epoch clock for deterministic TTL tests."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds
