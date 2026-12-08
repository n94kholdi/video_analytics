"""Global admission cap for the incident path.

``global_jobs_per_minute`` protects the GPU when many cameras crowd at once.
It is a sliding window, not a token bucket, so the cap is exact over any 60s
window and a burst cannot borrow from the next minute.

Rejection is a counted outcome with a reason, never a silent drop.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Mapping
import time


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    allowed: bool
    reason: str
    depth: int
    retry_after_seconds: float = 0.0


@dataclass
class GlobalRateLimiter:
    """Exact sliding-window cap. Bounded memory: one timestamp per admitted job."""

    jobs_per_minute: int = 30
    window_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    _admitted: deque[float] = field(default_factory=deque)
    rejected: int = 0
    admitted: int = 0

    def __post_init__(self) -> None:
        if self.jobs_per_minute < 1:
            raise ValueError("jobs_per_minute must be >= 1")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")

    def check(self, *, now: float | None = None) -> AdmissionDecision:
        moment = self.clock() if now is None else float(now)
        self._prune(moment)
        if len(self._admitted) < self.jobs_per_minute:
            return AdmissionDecision(
                allowed=True, reason="admitted", depth=len(self._admitted)
            )
        retry_after = (
            self.window_seconds - (moment - self._admitted[0])
            if self._admitted
            else 0.0
        )
        return AdmissionDecision(
            allowed=False,
            reason="global_cap",
            depth=len(self._admitted),
            retry_after_seconds=max(0.0, retry_after),
        )

    def admit(self, *, now: float | None = None) -> AdmissionDecision:
        decision = self.check(now=now)
        if decision.allowed:
            moment = self.clock() if now is None else float(now)
            self._admitted.append(moment)
            self.admitted += 1
            return AdmissionDecision(
                allowed=True, reason="admitted", depth=len(self._admitted)
            )
        self.rejected += 1
        return decision

    def snapshot(self, *, now: float | None = None) -> Mapping[str, float | int]:
        moment = self.clock() if now is None else float(now)
        self._prune(moment)
        return {
            "jobs_per_minute": self.jobs_per_minute,
            "window_seconds": self.window_seconds,
            "in_window": len(self._admitted),
            "admitted_total": self.admitted,
            "rejected_total": self.rejected,
        }

    def _prune(self, now: float) -> None:
        while self._admitted and now - self._admitted[0] >= self.window_seconds:
            self._admitted.popleft()
