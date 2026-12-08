"""Per-camera circuit breaker.

One camera that fails repeatedly must not restart the service, starve the other
cameras, or hammer the stream endpoint. Each camera owns one breaker: closed ->
open after N consecutive failures -> half-open probe after a jittered cooldown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import threading
from time import monotonic
from typing import Callable

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class BreakerConfig:
    """Thresholds are config-driven; the S8 default matches the ingest gateway."""

    failure_threshold: int = 5
    open_seconds: float = 30.0
    jitter_ratio: float = 0.1
    half_open_successes: int = 1

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.open_seconds <= 0:
            raise ValueError("open_seconds must be > 0")
        if not 0 <= self.jitter_ratio < 1:
            raise ValueError("jitter_ratio must be in [0, 1)")
        if self.half_open_successes < 1:
            raise ValueError("half_open_successes must be >= 1")


class CircuitBreaker:
    """Thread-safe breaker with an injectable clock and jitter source."""

    def __init__(
        self,
        name: str,
        *,
        config: BreakerConfig | None = None,
        clock: Callable[[], float] = monotonic,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if not name:
            raise ValueError("breaker name must not be empty")
        self.name = name
        self.config = config or BreakerConfig()
        self._clock = clock
        self._jitter = jitter
        self._lock = threading.Lock()
        self._state = CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at: float | None = None
        self._retry_at: float | None = None
        self._opens_total = 0
        self._half_open_probe = False

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._failures

    def cooldown_seconds(self) -> float:
        base = self.config.open_seconds
        spread = base * self.config.jitter_ratio
        return max(0.1, base + (self._jitter() * 2 - 1) * spread)

    def allow(self) -> bool:
        """True when work may run. Opens exactly one half-open probe."""

        with self._lock:
            if self._state == CLOSED:
                return True
            now = self._clock()
            if self._state == OPEN:
                if self._retry_at is not None and now >= self._retry_at:
                    self._state = HALF_OPEN
                    self._successes = 0
                    self._half_open_probe = True
                    return True
                return False
            if self._half_open_probe:
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            if self._state == HALF_OPEN:
                self._successes += 1
                self._half_open_probe = False
                if self._successes >= self.config.half_open_successes:
                    self._reset_locked()
                return
            self._failures = 0

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._state == HALF_OPEN:
                self._open_locked()
                return
            if self._state == CLOSED and self._failures >= self.config.failure_threshold:
                self._open_locked()

    def _open_locked(self) -> None:
        now = self._clock()
        self._state = OPEN
        self._opened_at = now
        self._retry_at = now + self.cooldown_seconds()
        self._opens_total += 1
        self._half_open_probe = False

    def _reset_locked(self) -> None:
        self._state = CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at = None
        self._retry_at = None
        self._half_open_probe = False

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def snapshot(self, now: float | None = None) -> dict[str, object]:
        with self._lock:
            current = self._clock() if now is None else now
            return {
                "name": self.name,
                "state": self._state,
                "consecutive_failures": self._failures,
                "opens_total": self._opens_total,
                "opened_at": self._opened_at,
                "retry_at": self._retry_at,
                "retry_in_seconds": (
                    None
                    if self._retry_at is None
                    else max(0.0, round(self._retry_at - current, 3))
                ),
            }


@dataclass
class BreakerRegistry:
    """Bounded registry: one breaker per camera id."""

    config: BreakerConfig = field(default_factory=BreakerConfig)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._breakers: dict[str, CircuitBreaker] = {}

    def for_camera(
        self,
        camera_id: str,
        *,
        clock: Callable[[], float] = monotonic,
        jitter: Callable[[], float] = random.random,
    ) -> CircuitBreaker:
        with self._lock:
            breaker = self._breakers.get(camera_id)
            if breaker is None:
                breaker = CircuitBreaker(
                    camera_id, config=self.config, clock=clock, jitter=jitter
                )
                self._breakers[camera_id] = breaker
            return breaker

    def snapshots(self) -> list[dict[str, object]]:
        with self._lock:
            breakers = list(self._breakers.values())
        return [breaker.snapshot() for breaker in sorted(breakers, key=lambda item: item.name)]
