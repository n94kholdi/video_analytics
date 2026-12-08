"""Per-rule cooldown with an injected clock.

The cooldown is a time gate in front of admission. It is keyed by the dedupe
key (``camera_id + rule_id + zone/track``), so one busy zone cannot silence a
second zone on the same camera.

State is bounded: keys expire after ``retention_seconds`` and the map is capped,
so a camera that produces a new track every second cannot grow it forever.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping
import time


@dataclass(frozen=True, slots=True)
class CooldownDecision:
    """Admission result for one dedupe key."""

    allowed: bool
    remaining_seconds: float = 0.0


class CooldownTracker:
    """Monotonic-clock cooldown registry."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        retention_seconds: float = 900.0,
        max_keys: int = 20_000,
    ) -> None:
        if retention_seconds <= 0:
            raise ValueError("retention_seconds must be > 0")
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        self._clock = clock
        self._retention = retention_seconds
        self._max_keys = max_keys
        self._last_fired: dict[str, float] = {}

    def check(
        self, key: str, cooldown_seconds: float, *, now: float | None = None
    ) -> CooldownDecision:
        """Read-only view: would this key be admitted right now?"""

        allowed, remaining = self._evaluate(key, cooldown_seconds, now)
        return CooldownDecision(allowed=allowed, remaining_seconds=remaining)

    def admit(
        self, key: str, cooldown_seconds: float, *, now: float | None = None
    ) -> CooldownDecision:
        """Admit and record the firing, or report how long the key must wait."""

        moment = self._now(now)
        allowed, remaining = self._evaluate(key, cooldown_seconds, moment)
        if not allowed:
            return CooldownDecision(allowed=False, remaining_seconds=remaining)
        self._last_fired[key] = moment
        self._evict(moment)
        return CooldownDecision(allowed=True)

    def release(self, key: str) -> None:
        """Forget one key. Used when the queue reports a duplicate."""

        self._last_fired.pop(key, None)

    def purge(self, *, now: float | None = None) -> int:
        return self._evict(self._now(now))

    def snapshot(self) -> Mapping[str, float]:
        return dict(self._last_fired)

    def __len__(self) -> int:
        return len(self._last_fired)

    def _evaluate(
        self, key: str, cooldown_seconds: float, now: float | None
    ) -> tuple[bool, float]:
        if cooldown_seconds <= 0:
            return True, 0.0
        moment = self._now(now)
        last = self._last_fired.get(key)
        if last is None:
            return True, 0.0
        elapsed = moment - last
        if elapsed >= cooldown_seconds:
            return True, 0.0
        return False, max(0.0, cooldown_seconds - elapsed)

    def _now(self, now: float | None) -> float:
        return self._clock() if now is None else float(now)

    def _evict(self, now: float) -> int:
        stale = [key for key, at in self._last_fired.items() if now - at > self._retention]
        for key in stale:
            del self._last_fired[key]
        overflow = len(self._last_fired) - self._max_keys
        if overflow > 0:
            oldest = sorted(self._last_fired, key=self._last_fired.__getitem__)[:overflow]
            for key in oldest:
                del self._last_fired[key]
        return len(stale)
