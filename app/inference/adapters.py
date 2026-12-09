"""Resident model adapters (S6).

Each adapter owns one model family. It loads once, warms up once, and never
unloads after a job. Task routing is by ``ModelRuntime.model_key``.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol

import numpy as np

from app.inference.config import InferenceConfig
from app.inference.residency import ResidencyError


class Adapter(Protocol):
    model_id: str
    task: str

    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def close(self) -> None: ...

    def describe(self) -> Mapping[str, Any]: ...

    def execute(self, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


class VlmAdapter:
    """Resident Qwen behind ``VideoInsightService``.

    Incident and fruit jobs share this one handle; priority and reservation are
    enforced by the gates in front of it, not by a second copy of the weights.
    """

    task = "vlm"

    def __init__(self, service: Any, model_id: str = "qwen-vl", *, unload_after_job: bool = False) -> None:
        self._service = service
        self.model_id = model_id
        self._loaded = False
        self.unload_after_job = unload_after_job

    def load(self) -> None:
        self._service.preload()
        self._loaded = True

    def warmup(self) -> None:
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        self._service.interpret([frame])

    def close(self) -> None:
        self._loaded = False
        self._service.unload()

    def describe(self) -> Mapping[str, Any]:
        return {
            "model_id": self.model_id,
            "loaded": self._loaded,
            "unload_after_job": self.unload_after_job,
            "service": type(self._service).__name__,
        }

    def execute(self, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        frames = payload.get("frames") or []
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames_required: at least one frame is required")
        if op == "interpret":
            return dict(self._service.interpret(frames))
        if op == "interpret_fruit_quality":
            kwargs = dict(payload.get("kwargs") or {})
            return dict(self._service.interpret_fruit_quality(frames, **kwargs))
        raise ValueError(f"unknown_op: {op}")


class AdapterExecutor:
    """``JobExecutor`` over a set of resident adapters in this process."""

    def __init__(self, config: InferenceConfig, adapters: Mapping[str, Adapter]) -> None:
        self.config = config
        self.adapters = dict(adapters)
        self.crashed: str | None = None

    def execute(self, task: str, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        adapter = self._adapter(task)
        return adapter.execute(op, payload)

    def ready(self, task: str) -> bool:
        try:
            adapter = self._adapter(task)
        except ResidencyError:
            return False
        return bool(adapter.describe().get("loaded"))

    def status(self) -> Mapping[str, Any]:
        return {
            "kind": "in-process",
            "models": {key: dict(adapter.describe()) for key, adapter in self.adapters.items()},
        }

    def stop(self) -> None:
        """Residency owns the model lifecycle; this executor only routes."""

        return None

    def _adapter(self, task: str) -> Adapter:
        key = self.config.model(task).model_key
        if key not in self.adapters:
            raise ResidencyError(f"{key}: adapter not registered in this process")
        return self.adapters[key]


def build_vlm_adapter(config: InferenceConfig) -> VlmAdapter:
    """Import the VLM service lazily so CPU-only services stay light."""

    from app.insights import VideoInsightService

    service = VideoInsightService()
    model_id = config.model("vlm_incident").max_pixels
    return VlmAdapter(
        service,
        model_id=f"qwen-vl-max-pixels-{model_id}",
        unload_after_job=config.unload_after_job,
    )
