"""Ring buffer: bounded in frames and bytes, drop-oldest, never grows."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from time import monotonic

import numpy as np
import pytest

from app.ingest.frame import FrameRef, frame_ref_from_payload
from app.ingest.ring import FrameRing

from .conftest import frame


def _ref(sequence: int, *, monotonic_ts: float | None = None, camera_id: str = "cam") -> FrameRef:
    return FrameRef.create(
        camera_id=camera_id,
        sequence=sequence,
        width=160,
        height=90,
        nbytes=frame().nbytes,
        ttl_ms=4000,
        decode_backend="synthetic",
        monotonic_ts=monotonic_ts,
    )


def test_drop_oldest_keeps_latest() -> None:
    ring = FrameRing("cam", max_frames=3, max_bytes=10 * 1024 * 1024)
    for sequence in range(1, 6):
        assert ring.push(frame(sequence), _ref(sequence))
    assert ring.depth == 3
    assert ring.dropped_oldest == 2
    assert ring.latest_ref().sequence == 5
    assert [slot.ref.sequence for slot in ring.entries()] == [3, 4, 5]
    assert ring.pushed == 5


def test_byte_cap_shrinks_depth_not_grows() -> None:
    one_frame = frame().nbytes
    ring = FrameRing("cam", max_frames=8, max_bytes=3 * one_frame)
    for sequence in range(1, 7):
        ring.push(frame(sequence), _ref(sequence))
    snapshot = ring.snapshot()
    assert snapshot["depth"] == 3
    assert snapshot["used_bytes"] <= 3 * one_frame
    assert snapshot["allocated_bytes"] <= 3 * one_frame
    assert snapshot["dropped_oldest"] == 3
    assert ring.max_bytes == 3 * one_frame


def test_oversized_frame_is_rejected_not_partially_stored() -> None:
    ring = FrameRing("cam", max_frames=4, max_bytes=1024)
    assert ring.push(frame(), _ref(1)) is False
    assert ring.depth == 0
    assert ring.rejected_oversize == 1


def test_expired_frame_is_rejected() -> None:
    ring = FrameRing("cam", max_frames=4, max_bytes=10 * 1024 * 1024, retention_ms=50)
    stale = _ref(1, monotonic_ts=monotonic() - 1.0)
    assert ring.push(frame(), stale) is False
    assert ring.rejected_expired == 1


def test_stale_sequence_is_rejected() -> None:
    ring = FrameRing("cam", max_frames=4, max_bytes=10 * 1024 * 1024)
    assert ring.push(frame(), _ref(5))
    assert ring.push(frame(), _ref(4)) is False
    assert ring.rejected_stale == 1
    assert ring.latest_ref().sequence == 5


def test_resize_on_format_change_clears_old_frames() -> None:
    ring = FrameRing("cam", max_frames=4, max_bytes=10 * 1024 * 1024)
    assert ring.push(frame(), _ref(1))
    ref = FrameRef.create(
        camera_id="cam",
        sequence=2,
        width=320,
        height=180,
        nbytes=frame(size=(180, 320)).nbytes,
        ttl_ms=4000,
        decode_backend="synthetic",
    )
    assert ring.push(frame(size=(180, 320)), ref)
    assert ring.format_changes == 1
    assert ring.depth == 1
    assert ring.latest_ref().sequence == 2


def test_window_returns_only_frames_inside_utc_bounds() -> None:
    ring = FrameRing("cam", max_frames=8, max_bytes=10 * 1024 * 1024)
    base = datetime.now(timezone.utc)
    for index in range(4):
        ref = FrameRef(
            camera_id="cam",
            sequence=index,
            captured_at_utc=base - timedelta(seconds=3 - index),
            monotonic_ts=monotonic(),
            width=160,
            height=90,
            nbytes=frame().nbytes,
            ttl_ms=4000,
            decode_backend="synthetic",
        )
        ring.push(frame(index), ref)
    slots = ring.window(base - timedelta(seconds=1.5), base, 8)
    assert [slot.ref.sequence for slot in slots] == [2, 3]
    assert len(ring.window(base - timedelta(seconds=1.5), base, 1)) == 1


def test_ring_memory_never_exceeds_cap_under_churn() -> None:
    ring = FrameRing("cam", max_frames=4, max_bytes=4 * frame().nbytes)
    peak = 0
    for sequence in range(1, 500):
        ring.push(frame(sequence % 255), _ref(sequence))
        peak = max(peak, ring.used_bytes)
    assert peak <= ring.max_bytes
    assert ring.depth <= 4


def test_camera_mismatch_is_rejected() -> None:
    ring = FrameRing("cam-a", max_frames=2, max_bytes=10 * 1024 * 1024)
    with pytest.raises(ValueError):
        ring.push(frame(), _ref(1, camera_id="cam-b"))


def test_ref_round_trip_and_age() -> None:
    ref = _ref(7)
    payload = ref.as_dict()
    rebuilt = frame_ref_from_payload(payload)
    assert rebuilt.camera_id == ref.camera_id
    assert rebuilt.sequence == ref.sequence
    assert rebuilt.age_ms >= 0
    assert payload["frame_uri"].endswith("/cameras/cam/frames/7")
    with pytest.raises(ValueError):
        frame_ref_from_payload({"camera_id": "cam"})
