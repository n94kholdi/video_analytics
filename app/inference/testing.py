"""Test doubles for the inference runtime (S6).

No torch and no GPU are required. The fake tracks a simulated VRAM number so a
1000-job run can prove the residency and growth contract on a CPU host.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Mapping

import numpy as np


@dataclass
class FakeVram:
    """Simulated GPU memory. ``leak_mb`` models a real leak per job."""

    base_mb: float = 2048.0
    per_job_mb: float = 0.0
    used_mb: float = field(init=False)

    def __post_init__(self) -> None:
        self.used_mb = self.base_mb

    def job(self) -> None:
        self.used_mb += self.per_job_mb


class FakeAdapter:
    """Resident fake model with deterministic latency and VRAM."""

    def __init__(
        self,
        task: str = "vlm",
        *,
        duration_ms: float = 5.0,
        load_ms: float = 0.0,
        warmup_ms: float = 0.0,
        vram: FakeVram | None = None,
        model_id: str = "fake-model",
    ) -> None:
        self.task = task
        self.model_id = model_id
        self.duration_ms = duration_ms
        self.load_ms = load_ms
        self.warmup_ms = warmup_ms
        self.vram = vram or FakeVram()
        self._loaded = False
        self.loads = 0
        self.unloads = 0
        self.jobs = 0
        self.peak_jobs = 0
        self._running = 0
        self._lock = threading.Lock()
        self.ops: list[str] = []
        self.hold: list[bytearray] = []

    def load(self) -> None:
        if self._loaded:
            return
        if self.load_ms:
            time.sleep(self.load_ms / 1000.0)
        self._loaded = True
        self.loads += 1

    def warmup(self) -> None:
        if self.warmup_ms:
            time.sleep(self.warmup_ms / 1000.0)

    def close(self) -> None:
        self._loaded = False
        self.unloads += 1

    def describe(self) -> Mapping[str, Any]:
        return {
            "model_id": self.model_id,
            "loaded": self._loaded,
            "loads": self.loads,
            "unloads": self.unloads,
            "jobs": self.jobs,
            "peak_concurrent_jobs": self.peak_jobs,
            "sim_vram_mb": round(self.vram.used_mb, 2),
            "unload_after_job": False,
        }

    def execute(self, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if op == "crash":
            raise SystemExit("fake crash requested")
        if op == "fail":
            raise RuntimeError("fake failure requested")
        with self._lock:
            self._running += 1
            self.peak_jobs = max(self.peak_jobs, self._running)
        try:
            if self.duration_ms:
                time.sleep(self.duration_ms / 1000.0)
            hold_mb = float(payload.get("hold_mb") or 0.0)
            if hold_mb:
                self.hold.append(bytearray(int(hold_mb * 1024 * 1024)))
            self.jobs += 1
            self.vram.job()
            self.ops.append(op)
            return {
                "task": self.task,
                "op": op,
                "job": self.jobs,
                "model_id": self.model_id,
                "frames": len(payload.get("frames") or []),
            }
        finally:
            with self._lock:
                self._running -= 1


def fake_frames(count: int = 1, size: int = 8) -> list[np.ndarray]:
    return [np.zeros((size, size, 3), dtype=np.uint8) for _ in range(count)]


def inference_config(**env: str):
    """Build an ``InferenceConfig`` from explicit env values (tests, scripts)."""

    from app.inference.config import load_inference_config

    overrides = {"INFERENCE_GPU_IDS": "0,1"}
    overrides.update(env)
    return load_inference_config(overrides)
