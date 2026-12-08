"""Fixed-size, byte-capped frame ring with drop-oldest semantics.

Invariants (S7 skill):
- The ring never grows with backlog. It is bounded in frames *and* bytes.
- Drop policy is oldest-first and every drop is counted.
- Readers never copy pixels out of the ring unless they ask for a specific
  sequence; the common path hands back a reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from typing import Iterable

import numpy as np

from app.ingest.frame import FrameRef


@dataclass(frozen=True, slots=True)
class RingSlot:
    ref: FrameRef
    frame: np.ndarray


class FrameRing:
    """Bounded ring buffer for one camera.

    ``max_bytes`` is a hard cap. When one frame is larger than the cap the frame
    is rejected, not stored partially. When the cap can only hold fewer frames
    than ``max_frames``, the depth shrinks to fit; it never exceeds the cap.
    """

    def __init__(
        self,
        camera_id: str,
        *,
        max_frames: int = 4,
        max_bytes: int = 4 * 1024 * 1024,
        retention_ms: int = 4000,
    ) -> None:
        if not camera_id:
            raise ValueError("ring_camera_id_empty")
        if max_frames < 1:
            raise ValueError("ring_max_frames_invalid")
        if max_bytes < 1:
            raise ValueError("ring_max_bytes_invalid")
        if retention_ms < 1:
            raise ValueError("ring_retention_invalid")
        self.camera_id = camera_id
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.retention_ms = retention_ms
        self._frames: list[RingSlot | None] = [None] * max_frames
        self._head = 0
        self._count = 0
        self._lock = Lock()
        self.frame_bytes = 0
        self.pushed = 0
        self.dropped_oldest = 0
        self.rejected_oversize = 0
        self.rejected_expired = 0
        self.rejected_stale = 0
        self.format_changes = 0
        self.last_ref: FrameRef | None = None

    # -- capacity ---------------------------------------------------------
    @property
    def depth(self) -> int:
        with self._lock:
            return self._count

    @property
    def allocated_bytes(self) -> int:
        """Bytes reserved by the usable slot pool, independent of occupancy."""

        with self._lock:
            if not self.frame_bytes:
                return 0
            return self.frame_bytes * self.resize_for(self.frame_bytes)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return sum(slot.ref.nbytes for slot in self._frames if slot is not None)

    def resize_for(self, frame_bytes: int) -> int:
        """Return the depth that fits ``frame_bytes`` inside the byte cap."""

        if frame_bytes <= 0:
            raise ValueError("ring_frame_bytes_invalid")
        return max(1, min(self.max_frames, self.max_bytes // frame_bytes))

    # -- write ------------------------------------------------------------
    def push(
        self,
        frame: np.ndarray,
        ref: FrameRef,
        *,
        now_monotonic: float | None = None,
    ) -> bool:
        """Store a frame. Returns False when the frame was not stored."""

        if frame is None or frame.size == 0:
            return False
        nbytes = int(frame.nbytes)
        now = monotonic() if now_monotonic is None else now_monotonic
        if nbytes > self.max_bytes:
            with self._lock:
                self.rejected_oversize += 1
            return False
        if ref.age_at(now) > self.retention_ms:
            with self._lock:
                self.rejected_expired += 1
            return False
        if ref.camera_id != self.camera_id:
            raise ValueError("ring_camera_mismatch")

        with self._lock:
            if self._count and self._frames[self._head - 1 if self._head else self.max_frames - 1] is not None:
                newest = self._frames[self._head - 1 if self._head else self.max_frames - 1]
                assert newest is not None
                if ref.sequence <= newest.ref.sequence:
                    self.rejected_stale += 1
                    return False
            depth = self.resize_for(nbytes)
            if nbytes != self.frame_bytes:
                if self.frame_bytes:
                    self.format_changes += 1
                self.frame_bytes = nbytes
                self._frames = [None] * self.max_frames
                self._head = 0
                self._count = 0
            if depth != self.max_frames:
                # Shrink the usable depth but keep the fixed allocation.
                if self._count > depth:
                    self._drop_locked(self._count - depth)
            slot = RingSlot(ref=ref, frame=frame)
            if self._count == depth:
                self._drop_locked(1)
            self._frames[self._head] = slot
            self._head = (self._head + 1) % self.max_frames
            self._count += 1
            self.pushed += 1
            self.last_ref = ref
            return True

    def count_dropped(self, count: int) -> None:
        """Account for frames the scheduler skipped, not for buffered frames."""

        with self._lock:
            self.dropped_oldest += max(0, count)

    def _drop_locked(self, count: int) -> None:
        for _ in range(count):
            if self._count == 0:
                return
            index = (self._head - self._count) % self.max_frames
            self._frames[index] = None
            self._count -= 1
            self.dropped_oldest += 1

    # -- read -------------------------------------------------------------
    def latest(self) -> RingSlot | None:
        with self._lock:
            if self._count == 0:
                return None
            index = (self._head - 1) % self.max_frames
            return self._frames[index]

    def latest_ref(self) -> FrameRef | None:
        slot = self.latest()
        return None if slot is None else slot.ref

    def get(self, sequence: int) -> RingSlot | None:
        with self._lock:
            for slot in self._frames:
                if slot is not None and slot.ref.sequence == sequence:
                    return slot
            return None

    def entries(self) -> list[RingSlot]:
        """Oldest-to-newest snapshot. Callers must not mutate the frames."""

        with self._lock:
            if self._count == 0:
                return []
            start = (self._head - self._count) % self.max_frames
            return [
                slot
                for slot in (
                    self._frames[(start + offset) % self.max_frames]
                    for offset in range(self._count)
                )
                if slot is not None
            ]

    def window(
        self, start_utc: datetime, end_utc: datetime, frames: int
    ) -> list[RingSlot]:
        """Frames inside a UTC window, newest-last, capped at ``frames``."""

        start = start_utc.astimezone(timezone.utc)
        end = end_utc.astimezone(timezone.utc)
        selected = [
            slot
            for slot in self.entries()
            if start <= slot.ref.captured_at_utc.astimezone(timezone.utc) <= end
        ]
        return selected[-max(1, frames):]

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "camera_id": self.camera_id,
                "depth": self._count,
                "max_frames": self.max_frames,
                "max_bytes": self.max_bytes,
                "used_bytes": sum(
                    slot.ref.nbytes for slot in self._frames if slot is not None
                ),
                "allocated_bytes": (
                    self.frame_bytes * self.resize_for(self.frame_bytes)
                    if self.frame_bytes
                    else 0
                ),
                "pushed": self.pushed,
                "dropped_oldest": self.dropped_oldest,
                "rejected_oversize": self.rejected_oversize,
                "rejected_expired": self.rejected_expired,
                "rejected_stale": self.rejected_stale,
                "format_changes": self.format_changes,
                "last_sequence": None if self.last_ref is None else self.last_ref.sequence,
            }


def total_bytes(rings: Iterable[FrameRing]) -> int:
    return sum(ring.allocated_bytes for ring in rings)
