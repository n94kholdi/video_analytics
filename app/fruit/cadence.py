"""Fruit cadence: 5/30/60 minutes, per-camera phase, and bounded jitter.

Cadence rules (PLANNING section 7):

- ``next_due`` is computed from the camera id, so the slot is stable across
  restarts and machines.
- A missed window advances from now. It is never replayed as a burst.
- Quality runs only on count slots where ``slot % (quality / count) == 0``. The
  rule is identical to the legacy Next.js ``qualityDue`` helper, so the two
  stages keep their previous relationship.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from app.fruit.model import FruitProfile
from app.scheduler.cadence import JitterPolicy, next_due, spread_burst


@dataclass(frozen=True, slots=True)
class FruitCadence:
    jitter_ratio: float = 0.1
    jitter_window_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")
        if self.jitter_window_seconds < 0:
            raise ValueError("jitter_window_seconds must be >= 0")

    @property
    def policy(self) -> JitterPolicy:
        return JitterPolicy(
            window_seconds=self.jitter_window_seconds, ratio=self.jitter_ratio
        )

    def next_due(self, profile: FruitProfile, now: float) -> float:
        return next_due(
            profile.camera_id,
            profile.count_interval_seconds,
            now,
            policy=self.policy,
        )

    def spread(self, profiles: Iterable[FruitProfile], now: float) -> dict[str, float]:
        """Start times for a fleet that becomes due at the same instant."""

        table = {profile.camera_id: profile for profile in profiles}
        if not table:
            return {}
        interval = min(
            profile.count_interval_seconds for profile in table.values()
        )
        return spread_burst(
            table.keys(), now, interval_seconds=interval, policy=self.policy
        )

    def quality_due(self, now: float, count_minutes: int, quality_minutes: int) -> bool:
        """Quality shares the count slot only when the interval divides evenly."""

        if count_minutes < 1 or quality_minutes < 1:
            return False
        if quality_minutes % count_minutes != 0:
            return False
        slot = math.floor(now / (count_minutes * 60.0))
        return slot % (quality_minutes // count_minutes) == 0
