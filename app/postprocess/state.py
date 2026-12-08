"""Trigger condition gate: fire, repeat, and clear.

Semantics from PLANNING section 7.2:

- Activate when the crowding condition becomes true, and fire immediately.
- While it holds, fire every ``repeat_seconds`` (default 30).
- After the condition disappears, wait ``clear_after_seconds`` (default 60)
  before the trigger deactivates. A condition that reappears inside the clear
  window is a continuation, not a new activation.

The gate is per camera and holds no timers. It is polled on each light pass,
which is why it can live in the postprocess worker and not in a web process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping
import time


@dataclass(frozen=True, slots=True)
class GateDecision:
    """One gate poll. ``reason`` is a stable, countable label."""

    fire: bool
    active: bool
    reason: str
    clear_remaining_seconds: float = 0.0


@dataclass
class _CameraGate:
    active: bool = False
    last_fired: float = 0.0
    clear_since: float | None = None
    activations: int = 0
    clears: int = 0


@dataclass
class TriggerGate:
    """Per-camera repeat and clear state."""

    repeat_seconds: float = 30.0
    clear_after_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    _cameras: dict[str, _CameraGate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.repeat_seconds <= 0:
            raise ValueError("repeat_seconds must be > 0")
        if self.clear_after_seconds < 0:
            raise ValueError("clear_after_seconds must be >= 0")

    def poll(
        self, camera_id: str, condition: bool, *, now: float | None = None
    ) -> GateDecision:
        moment = self.clock() if now is None else float(now)
        state = self._cameras.setdefault(camera_id, _CameraGate())
        if condition:
            state.clear_since = None
            if not state.active:
                state.active = True
                state.activations += 1
                state.last_fired = moment
                return GateDecision(fire=True, active=True, reason="activated")
            if moment - state.last_fired >= self.repeat_seconds:
                state.last_fired = moment
                return GateDecision(fire=True, active=True, reason="repeat")
            return GateDecision(fire=False, active=True, reason="repeat_wait")

        if not state.active:
            return GateDecision(fire=False, active=False, reason="idle")
        if state.clear_since is None:
            state.clear_since = moment
        remaining = self.clear_after_seconds - (moment - state.clear_since)
        if remaining <= 0:
            state.active = False
            state.clears += 1
            state.clear_since = None
            return GateDecision(fire=False, active=False, reason="cleared")
        return GateDecision(
            fire=False,
            active=True,
            reason="clear_wait",
            clear_remaining_seconds=max(0.0, remaining),
        )

    def is_active(self, camera_id: str) -> bool:
        state = self._cameras.get(camera_id)
        return bool(state and state.active)

    def forget(self, camera_id: str) -> None:
        self._cameras.pop(camera_id, None)

    def snapshot(self) -> Mapping[str, dict[str, float | bool]]:
        return {
            camera_id: {
                "active": state.active,
                "last_fired": state.last_fired,
                "clear_since": -1.0 if state.clear_since is None else state.clear_since,
                "activations": float(state.activations),
                "clears": float(state.clears),
            }
            for camera_id, state in self._cameras.items()
        }
