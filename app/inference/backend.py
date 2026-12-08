"""Inference backend selection (S6).

Heavy work runs in the dedicated gateway process when ``INFERENCE_VLM_URL`` is
set. The in-process path stays available so a single-container deployment and
the test suite still work; it obeys the same residency and gate contract.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Protocol

from app.inference.adapters import Adapter, AdapterExecutor, VlmAdapter
from app.inference.client import HttpInferenceClient
from app.inference.config import InferenceConfig, load_inference_config
from app.inference.residency import ResidentRegistry
from app.inference.runtime import InferenceService

logger = logging.getLogger(__name__)


class Backend(Protocol):
    def start(self) -> None: ...

    def stop(self) -> None: ...

    def ready(self) -> bool: ...

    def submit(
        self, task: str, op: str, payload: Mapping[str, Any], **kwargs: Any
    ) -> Mapping[str, Any]: ...

    def status(self) -> Mapping[str, Any]: ...


class RemoteBackend:
    """Talks to the heavy gateway. Holds no model weights."""

    def __init__(self, client: HttpInferenceClient) -> None:
        self.client = client
        self._started = False

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False

    def ready(self) -> bool:
        return self.client.ready()

    def submit(
        self, task: str, op: str, payload: Mapping[str, Any], **kwargs: Any
    ) -> Mapping[str, Any]:
        deadline_ms = kwargs.get("deadline_ms")
        return self.client.infer(task, op, payload, deadline_ms=deadline_ms)

    def status(self) -> Mapping[str, Any]:
        state = dict(self.client.status())
        state["kind"] = "remote"
        state["url"] = self.client.base_url
        return state


class LocalBackend:
    """Resident models in this process, behind the same gates."""

    def __init__(self, config: InferenceConfig, adapters: Mapping[str, Adapter] | None = None):
        self.config = config
        self._adapters = dict(adapters) if adapters is not None else self._default_adapters()
        self.registry = ResidentRegistry()
        for key, adapter in self._adapters.items():
            adapter.task = key
            self.registry.register(adapter)
        self.executor = AdapterExecutor(config, self._adapters)
        self.service = InferenceService(config, self.executor)
        self._started = False
        self.load_error: str | None = None

    def _default_adapters(self) -> dict[str, Adapter]:
        adapters: dict[str, Adapter] = {}
        for key in self.config.model_keys():
            if key == "vlm":
                from app.insights import VideoInsightService

                adapters[key] = VlmAdapter(VideoInsightService())
        return adapters

    def start(self) -> None:
        """Warm resident models, then start the gates.

        A load failure is recorded and readiness stays false. It never aborts the
        whole service, so the light path keeps serving and the error is visible
        on ``/readyz`` and ``/api/v1/inference/status``.
        """

        if self._started:
            return
        if self.config.preload:
            try:
                self.registry.load_all(self.config.warmup_iterations)
            except Exception as exc:  # noqa: BLE001 - residency must degrade, not crash
                self.load_error = f"{type(exc).__name__}: {exc}"
                logger.error("inference model load failed: %s", self.load_error)
        self.service.start()
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        self.service.stop(reason="shutdown")
        self.registry.unload_all(reason="shutdown")
        self._started = False

    def ready(self) -> bool:
        if self.load_error is not None:
            return False
        if not self.config.preload:
            return self._started and self.service.ready()
        return self._started and self.service.ready() and self.registry.is_ready()

    def submit(
        self, task: str, op: str, payload: Mapping[str, Any], **kwargs: Any
    ) -> Mapping[str, Any]:
        result = self.service.submit(task, op, payload, **kwargs)
        return dict(result.data)

    def status(self) -> Mapping[str, Any]:
        state = dict(self.service.status())
        state["residency"] = self.registry.describe()
        state["load_error"] = self.load_error
        state["kind"] = "local"
        return state


def build_backend(config: InferenceConfig | None = None) -> Backend:
    resolved = config or load_inference_config()
    if resolved.vlm_url:
        return RemoteBackend(HttpInferenceClient(resolved.vlm_url))
    return LocalBackend(resolved)
