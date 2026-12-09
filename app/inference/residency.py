"""Model residency and VRAM trace (S6).

Invariant: a model loads once at startup, warms up before readiness, and is only
unloaded by an explicit maintenance action. There is no per-job unload path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import shutil
import subprocess
import time
from typing import Any, Callable, Mapping, Protocol


class ResidencyError(RuntimeError):
    """Raised when residency is requested in an invalid state."""


class ModelAdapter(Protocol):
    """One resident model. Implementations must not unload after a job."""

    task: str
    model_id: str

    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def close(self) -> None: ...

    def describe(self) -> Mapping[str, Any]: ...


@dataclass(slots=True)
class ResidencyState:
    task: str
    model_id: str
    status: str = "cold"
    loaded_at: float | None = None
    warmed_at: float | None = None
    warmup_count: int = 0
    unload_count: int = 0
    last_unload_reason: str | None = None
    load_error: str | None = None
    last_load_seconds: float | None = None


MAINTENANCE_REASONS = frozenset({"maintenance", "shutdown", "rollback", "oomsafe"})
JOB_RELEASE_REASON = "job"


class ResidentRegistry:
    """Owns every model handle for one process role.

    The default policy is resident: only a maintenance action unloads a model.
    ``allow_job_release`` is the opt-in for ``sequential_release`` on a host
    that cannot hold every heavy model in VRAM at once.
    """

    def __init__(
        self,
        *,
        loader: Callable[[], Mapping[str, Any]] | None = None,
        allow_job_release: bool = False,
    ) -> None:
        self._adapters: dict[str, ModelAdapter] = {}
        self._states: dict[str, ResidencyState] = {}
        self._loader = loader
        self.allow_job_release = allow_job_release

    def register(self, adapter: ModelAdapter) -> None:
        if adapter.task in self._adapters:
            raise ResidencyError(f"{adapter.task}: model already registered")
        self._adapters[adapter.task] = adapter
        self._states[adapter.task] = ResidencyState(
            task=adapter.task, model_id=adapter.model_id
        )

    def tasks(self) -> tuple[str, ...]:
        return tuple(self._adapters)

    def adapter(self, task: str) -> ModelAdapter:
        try:
            return self._adapters[task]
        except KeyError as exc:
            raise ResidencyError(f"{task}: model is not registered") from exc

    def load_all(self, warmup_iterations: int = 1) -> None:
        """Load and warm every registered model. Idempotent."""

        for task in self._adapters:
            self.load(task, warmup_iterations=warmup_iterations)

    def load(self, task: str, *, warmup_iterations: int = 1) -> None:
        state = self._state(task)
        if state.status in {"ready", "loading"}:
            return
        adapter = self.adapter(task)
        state.status = "loading"
        started = time.monotonic()
        try:
            adapter.load()
            state.loaded_at = time.monotonic()
            for _ in range(max(0, warmup_iterations)):
                adapter.warmup()
                state.warmup_count += 1
        except Exception as exc:  # noqa: BLE001 - state must record any failure
            state.status = "failed"
            state.load_error = f"{type(exc).__name__}: {exc}"
            raise
        state.warmed_at = time.monotonic()
        state.status = "ready"
        state.last_load_seconds = round(time.monotonic() - started, 3)

    def unload(self, task: str, *, reason: str) -> bool:
        """Unload a model. ``job`` is allowed only under sequential release."""

        allowed = reason in MAINTENANCE_REASONS or (
            self.allow_job_release and reason == JOB_RELEASE_REASON
        )
        if not allowed:
            raise ResidencyError(
                f"{task}: unload reason {reason!r} is not maintenance; "
                "models stay resident between jobs"
            )
        state = self._state(task)
        if state.status == "cold":
            return False
        self.adapter(task).close()
        state.status = "cold"
        state.unload_count += 1
        state.last_unload_reason = reason
        state.loaded_at = None
        state.warmed_at = None
        return True

    def unload_all(self, *, reason: str) -> int:
        return sum(1 for task in self._adapters if self.unload(task, reason=reason))

    def is_ready(self) -> bool:
        return bool(self._states) and all(
            state.status == "ready" for state in self._states.values()
        )

    def describe(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready(),
            "models": {
                task: {
                    "model_id": state.model_id,
                    "status": state.status,
                    "warmup_count": state.warmup_count,
                    "unload_count": state.unload_count,
                    "last_unload_reason": state.last_unload_reason,
                    "loaded_at": state.loaded_at,
                    "warmed_at": state.warmed_at,
                    "load_error": state.load_error,
                    "last_load_seconds": state.last_load_seconds,
                }
                for task, state in self._states.items()
            },
        }

    def total_unloads(self) -> int:
        return sum(state.unload_count for state in self._states.values())

    def _state(self, task: str) -> ResidencyState:
        try:
            return self._states[task]
        except KeyError as exc:
            raise ResidencyError(f"{task}: model is not registered") from exc


@dataclass(slots=True)
class VramSample:
    ts: float
    gpu: int
    used_mb: float
    total_mb: float
    util_pct: float | None = None
    temperature_c: float | None = None


def nvidia_smi_available() -> bool:
    return shutil.which("nvidia-smi") is not None


def sample_vram() -> list[VramSample]:
    """Read per-GPU VRAM. Returns an empty list when no driver is present."""

    if not nvidia_smi_available():
        return []
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if completed.returncode != 0:
        return []
    now = time.time()
    samples: list[VramSample] = []
    for line in completed.stdout.strip().splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            samples.append(
                VramSample(
                    ts=now,
                    gpu=int(parts[0]),
                    used_mb=float(parts[1]),
                    total_mb=float(parts[2]),
                    util_pct=float(parts[3]) if len(parts) > 3 else None,
                    temperature_c=float(parts[4]) if len(parts) > 4 else None,
                )
            )
        except ValueError:
            continue
    return samples


@dataclass(slots=True)
class VramTrace:
    """Bounded VRAM series with a growth verdict over a long job run."""

    gpu: int | None = None
    max_samples: int = 4096
    samples: list[VramSample] = field(default_factory=list)

    def observe(self) -> VramSample | None:
        batch = sample_vram()
        if not batch:
            return None
        selected = next(
            (item for item in batch if self.gpu is None or item.gpu == self.gpu), None
        )
        if selected is None:
            return None
        self.samples.append(selected)
        if len(self.samples) > self.max_samples:
            del self.samples[: len(self.samples) - self.max_samples]
        return selected

    def verdict(self, *, growth_mb: float = 256.0, window: int = 100) -> dict[str, Any]:
        if len(self.samples) < 2:
            return {
                "available": False,
                "reason": "no vram samples (driver or nvidia-smi unavailable)",
                "samples": len(self.samples),
            }
        plateau_start = self.samples[min(len(self.samples) - 1, window)].used_mb
        last = self.samples[-1].used_mb
        values = [item.used_mb for item in self.samples]
        return {
            "available": True,
            "samples": len(self.samples),
            "gpu": self.samples[-1].gpu,
            "total_mb": self.samples[-1].total_mb,
            "min_mb": round(min(values), 1),
            "max_mb": round(max(values), 1),
            "first_mb": round(values[0], 1),
            "plateau_mb": round(plateau_start, 1),
            "last_mb": round(last, 1),
            "growth_after_plateau_mb": round(last - plateau_start, 1),
            "growth_within_budget": (last - plateau_start) <= growth_mb,
            "budget_mb": growth_mb,
        }

    def to_csv(self) -> str:
        lines = ["ts,gpu,used_mb,total_mb,util_pct,temperature_c"]
        lines.extend(
            f"{item.ts:.3f},{item.gpu},{item.used_mb:.1f},{item.total_mb:.1f},"
            f"{'' if item.util_pct is None else round(item.util_pct, 1)},"
            f"{'' if item.temperature_c is None else round(item.temperature_c, 1)}"
            for item in self.samples
        )
        return "\n".join(lines) + "\n"
