"""Inference isolation and model residency (S6).

- ``config``: GPU map, batch size, concurrency caps from the capacity profile.
- ``admission``: bounded priority gates with reserved incident capacity.
- ``residency``: load once, warm up, maintenance-only unload, VRAM trace.
- ``runtime``: dispatchers and deadlines in front of resident models.
- ``supervisor``/``worker``: one pinned OS process per model role.
- ``serve``: the heavy gateway service.
- ``backend``: remote gateway or in-process fallback for the light service.
"""

from app.inference.admission import AdmissionRejected, GateSet, ModelGate
from app.inference.backend import LocalBackend, RemoteBackend, build_backend
from app.inference.client import HttpInferenceClient
from app.inference.config import (
    ConfigError,
    InferenceConfig,
    ModelRuntime,
    load_inference_config,
)
from app.inference.residency import ResidentRegistry, VramTrace
from app.inference.runtime import (
    InferenceError,
    InferenceService,
    InferenceTimeout,
    InferenceUnavailable,
)

__all__ = [
    "AdmissionRejected",
    "ConfigError",
    "GateSet",
    "HttpInferenceClient",
    "InferenceConfig",
    "InferenceError",
    "InferenceService",
    "InferenceTimeout",
    "InferenceUnavailable",
    "LocalBackend",
    "ModelGate",
    "ModelRuntime",
    "RemoteBackend",
    "ResidentRegistry",
    "VramTrace",
    "build_backend",
    "load_inference_config",
]
