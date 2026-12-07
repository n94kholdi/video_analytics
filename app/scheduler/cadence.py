"""Deterministic per-camera phase and jitter.

Two rules from PLANNING section 7:

1. ``phase = hash(camera_id) % interval`` so a camera keeps a stable slot.
2. A burst of due cameras is spread by a deterministic per-camera offset, so
   80 cameras that become due together never start together.

The hash is ``blake2b``, not ``hash()``: ``hash()`` is salted per process and
would move every camera on restart.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

_DIGEST_BYTES = 8
_MS = 1000.0


def _digest(camera_id: str, salt: bytes = b"") -> int:
    payload = salt + camera_id.encode("utf-8")
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=_DIGEST_BYTES).digest(), "big"
    )


def phase_seconds(camera_id: str, interval_seconds: float) -> float:
    """Stable offset inside the interval. Same camera, same slot, every run."""

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be > 0")
    interval_ms = max(1, int(round(interval_seconds * _MS)))
    return (_digest(camera_id, b"phase|") % interval_ms) / _MS


@dataclass(frozen=True, slots=True)
class JitterPolicy:
    """Bounded spread applied to a due burst.

    ``window_seconds`` caps the absolute spread. ``ratio`` caps it relative to
    the interval, so a 60s window cannot eat a 30s interval.
    """

    window_seconds: float = 60.0
    ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.window_seconds < 0:
            raise ValueError("window_seconds must be >= 0")
        if not 0 <= self.ratio < 1:
            raise ValueError("ratio must be in [0, 1)")

    def effective_window(self, interval_seconds: float) -> float:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        bounded = interval_seconds * self.ratio if self.ratio > 0 else interval_seconds
        return min(self.window_seconds, bounded)

    def offset_seconds(self, camera_id: str, interval_seconds: float) -> float:
        """Deterministic offset in ``[0, effective_window)``."""

        return _offset(camera_id, self.effective_window(interval_seconds))

    def burst_window(self, interval_seconds: float) -> float:
        """Absolute spread for a due burst, never wider than the interval."""

        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        return min(self.window_seconds, interval_seconds)


def _offset(camera_id: str, window: float) -> float:
    if window <= 0:
        return 0.0
    window_ms = max(1, int(round(window * _MS)))
    return (_digest(camera_id, b"jitter|") % window_ms) / _MS


def next_due(
    camera_id: str,
    interval_seconds: float,
    now: float,
    *,
    policy: JitterPolicy | None = None,
    phase: bool = True,
) -> float:
    """Next scheduled slot strictly after ``now``.

    A missed window is never replayed: the function always returns exactly one
    future slot. It never returns ``now`` for a long-missed camera, so a
    scheduler restart with 80 stale cameras produces one job each, not a burst
    of every missed interval.
    """

    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be > 0")
    jitter = policy or JitterPolicy()
    anchor = phase_seconds(camera_id, interval_seconds) if phase else 0.0
    # Enforce a minimum gap from the previous run. Without it, a job whose
    # first slot was set by burst spreading can be re-aligned to a phase slot
    # only seconds later, which looks like a herd at the end of the window.
    min_gap = interval_seconds * (1.0 - 2.0 * jitter.ratio)
    earliest = now + max(0.0, min_gap)
    slot = math.ceil((earliest - anchor) / interval_seconds - 1e-9)
    due = anchor + slot * interval_seconds
    while due <= now:  # never return the past, even at a slot boundary
        slot += 1
        due = anchor + slot * interval_seconds
    due += jitter.offset_seconds(camera_id, interval_seconds)
    if due <= now:
        due = now + jitter.offset_seconds(camera_id, interval_seconds)
        if due <= now:
            due = now + max(0.001, interval_seconds * 0.01)
    return due


def due_after_miss(
    camera_id: str,
    interval_seconds: float,
    now: float,
    *,
    policy: JitterPolicy | None = None,
) -> float:
    """Catch-up slot for a job that was claimed but never ran.

    The job is retried once, inside the jitter window, not at ``now``.
    """

    jitter = policy or JitterPolicy()
    return now + _offset(camera_id, jitter.burst_window(interval_seconds))


def spread_burst(
    camera_ids: Iterable[str],
    now: float,
    *,
    interval_seconds: float,
    policy: JitterPolicy | None = None,
) -> dict[str, float]:
    """Start times for cameras that are due at the same instant.

    Deterministic in the camera id, so a restart of two replicas computes the
    same plan without coordination.
    """

    jitter = policy or JitterPolicy()
    window = jitter.burst_window(interval_seconds)
    if window <= 0:
        return {camera_id: now for camera_id in camera_ids}
    return {
        camera_id: now + _offset(camera_id, window)
        for camera_id in camera_ids
    }
