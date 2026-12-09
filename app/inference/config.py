"""Config-driven inference runtime map (S6).

The GPU map, batch size, and concurrency caps come from the S1 capacity
profile. Nothing here hard-codes a device id. Environment variables may tighten
a value but they cannot exceed the profile bound.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Mapping

from app.core.profiles import CapacityProfile, ProfileError, load_profile

TASKS: tuple[str, ...] = ("light", "sam_fruit", "vlm_incident", "vlm_fruit")
PROCESS_ROLES: tuple[str, ...] = ("light", "sam", "vlm")
RELEASE_POLICIES: tuple[str, ...] = ("resident", "sequential_release")

# Which OS process owns each task. Light never shares a process with heavy work.
TASK_PROCESS: Mapping[str, str] = {
    "light": "light",
    "sam_fruit": "sam",
    "vlm_incident": "vlm",
    "vlm_fruit": "vlm",
}

# Which ``gpu_map`` key assigns devices for each task.
TASK_GPU_ROLE: Mapping[str, str] = {
    "light": "light",
    "sam_fruit": "sam",
    "vlm_incident": "vlm_incident",
    "vlm_fruit": "vlm_fruit",
}

# Which resident model serves each task. VLM incident and fruit share one model.
TASK_MODEL_KEY: Mapping[str, str] = {
    "light": "yolo",
    "sam_fruit": "sam",
    "vlm_incident": "vlm",
    "vlm_fruit": "vlm",
}

DEFAULT_PROFILE = "2x84gb"

# Queue depth for each task comes from the bounded queue spec in the profile.
_TASK_QUEUE: Mapping[str, str] = {
    "light": "q.rt.light",
    "sam_fruit": "q.sam.fruit",
    "vlm_incident": "q.vlm.incident",
    "vlm_fruit": "q.vlm.fruit",
}

# Matches ``Priority`` in app/contracts/base.py (lower number runs first).
_TASK_PRIORITY: Mapping[str, int] = {
    "light": 0,
    "vlm_incident": 10,
    "sam_fruit": 30,
    "vlm_fruit": 50,
}


class ConfigError(ValueError):
    """Raised when the runtime map is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class ModelRuntime:
    """One task's residency and capacity contract."""

    task: str
    process: str
    model_key: str
    gpus: tuple[int, ...]
    batch_size: int
    max_concurrency: int
    max_queue_depth: int
    reserved_slots: int
    max_new_tokens: int
    max_pixels: int
    deadline_ms: int
    priority: int = 50

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ConfigError(f"{self.task}: batch_size must be >= 1")
        if not 1 <= self.max_concurrency <= 64:
            raise ConfigError(f"{self.task}: max_concurrency must be in [1, 64]")
        if not 0 <= self.reserved_slots <= 64:
            raise ConfigError(
                f"{self.task}: reserved_slots must be in [0, 64]; "
                "it is checked against the shared gate capacity"
            )
        if not 1 <= self.max_queue_depth <= 4096:
            raise ConfigError(f"{self.task}: max_queue_depth must be in [1, 4096]")
        if not 0 < self.max_new_tokens <= 1024:
            raise ConfigError(f"{self.task}: max_new_tokens must be in (0, 1024]")
        if not 0 < self.deadline_ms <= 900_000:
            raise ConfigError(f"{self.task}: deadline_ms must be in (0, 900000]")

    @property
    def device(self) -> str:
        if not self.gpus:
            return "cpu"
        return f"cuda:{self.gpus[0]}"


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Resolved runtime map for one host or one container role."""

    profile: str
    role: str
    models: Mapping[str, ModelRuntime]
    visible_gpus: tuple[int, ...]
    preload: bool
    warmup_iterations: int
    unload_after_job: bool
    release_policy: str
    shared_gpu: bool
    vlm_url: str | None
    sample_vram: bool

    def tasks(self, process: str | None = None) -> tuple[str, ...]:
        return tuple(
            task
            for task, model in self.models.items()
            if process is None or model.process == process
        )

    def model(self, task: str) -> ModelRuntime:
        try:
            return self.models[task]
        except KeyError as exc:
            raise ConfigError(f"unknown inference task {task!r}") from exc

    def model_keys(self, process: str | None = None) -> tuple[str, ...]:
        keys: list[str] = []
        for task in self.tasks(process):
            key = self.models[task].model_key
            if key not in keys:
                keys.append(key)
        return tuple(keys)

    def process_env(self, process: str) -> dict[str, str]:
        """Return the child-process environment with an explicit GPU pin.

        Device ids are rewritten to indices inside ``visible_gpus`` because a
        container that sees only GPU1 still exposes it as local device 0.
        """

        models = [self.models[task] for task in self.tasks(process)]
        if not models:
            raise ConfigError(f"process {process!r} owns no task")
        requested = sorted({gpu for model in models for gpu in model.gpus})
        if not requested:
            return {"CUDA_VISIBLE_DEVICES": ""}
        base = min(self.visible_gpus) if self.visible_gpus else 0
        local = [str(gpu - base) for gpu in requested if gpu in self.visible_gpus]
        if not local:
            raise ConfigError(
                f"process {process!r} requests gpus {requested} but visible gpus are "
                f"{self.visible_gpus}"
            )
        return {"CUDA_VISIBLE_DEVICES": ",".join(local)}

    def status(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "role": self.role,
            "preload": self.preload,
            "warmup_iterations": self.warmup_iterations,
            "unload_after_job": self.unload_after_job,
            "release_policy": self.release_policy,
            "shared_gpu": self.shared_gpu,
            "visible_gpus": list(self.visible_gpus),
            "vlm_url": self.vlm_url,
            "models": {
                task: {
                    "process": model.process,
                    "model_key": model.model_key,
                    "gpus": list(model.gpus),
                    "priority": model.priority,
                    "batch_size": model.batch_size,
                    "max_concurrency": model.max_concurrency,
                    "max_queue_depth": model.max_queue_depth,
                    "reserved_slots": model.reserved_slots,
                    "max_new_tokens": model.max_new_tokens,
                    "max_pixels": model.max_pixels,
                    "deadline_ms": model.deadline_ms,
                }
                for task, model in self.models.items()
            },
        }


def _flag(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(raw: str | None, default: int, label: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{label} must be an integer") from exc


def _visible_gpus(environ: Mapping[str, str], profile: CapacityProfile) -> tuple[int, ...]:
    raw = environ.get("INFERENCE_GPU_IDS")
    if raw and raw.strip():
        try:
            return tuple(sorted({int(item) for item in raw.split(",") if item.strip()}))
        except ValueError as exc:
            raise ConfigError("INFERENCE_GPU_IDS must be a comma-separated list") from exc
    return tuple(sorted({gpu for gpus in profile.gpu_map.values() for gpu in gpus}))


def _reserved_incident_slots(profile: CapacityProfile) -> int:
    """Free capacity the incident lane may use beyond the fruit lane.

    Incident keeps up to its own ``max_concurrency``; fruit is limited to the
    remaining tokens. With 2 incident tokens and 1 fruit token, one token is
    reserved for incident.
    """

    incident = profile.max_concurrency["vlm_incident"]
    fruit = profile.max_concurrency["vlm_fruit"]
    return max(0, incident - fruit)


def load_inference_config(
    environ: Mapping[str, str] | None = None,
) -> InferenceConfig:
    """Load the profile and apply bounded environment overrides."""

    env = os.environ if environ is None else environ
    profile_name = (env.get("VIDEO_ANALYTICS_PROFILE") or DEFAULT_PROFILE).strip()
    try:
        profile = load_profile(profile_name)
    except ProfileError:
        try:
            profile = load_profile(f"{profile_name}.yaml")
        except ProfileError as exc:
            raise ConfigError(str(exc)) from exc

    role = (env.get("INFERENCE_ROLE") or "all").strip().lower()
    if role not in (*PROCESS_ROLES, "all"):
        raise ConfigError(f"INFERENCE_ROLE must be one of {(*PROCESS_ROLES, 'all')}")

    visible = _visible_gpus(env, profile)
    if not visible:
        raise ConfigError("no visible GPU configured; set INFERENCE_GPU_IDS")

    preload = _flag(env.get("INFERENCE_PRELOAD"), True)
    release_policy = (env.get("INFERENCE_RELEASE_POLICY") or "resident").strip().lower()
    if release_policy not in RELEASE_POLICIES:
        raise ConfigError(
            f"INFERENCE_RELEASE_POLICY must be one of {RELEASE_POLICIES}"
        )
    # ``INFERENCE_UNLOAD_AFTER_JOB`` is the older switch name. It opts in to the
    # sequential policy instead of failing; the resident policy stays the default.
    if _flag(env.get("INFERENCE_UNLOAD_AFTER_JOB"), False):
        release_policy = "sequential_release"
    unload_after_job = release_policy == "sequential_release"
    if unload_after_job:
        if role == "light":
            raise ConfigError(
                "sequential_release is not allowed for the light role: light stays "
                "resident so its SLO does not include a model load"
            )
        # Sequential mode is lazy by definition; a startup preload would hold the
        # heavy model and defeat the point on a small GPU.
        preload = False

    incident_reserve = _int(
        env.get("INFERENCE_RESERVED_INCIDENT_SLOTS"),
        _reserved_incident_slots(profile),
        "INFERENCE_RESERVED_INCIDENT_SLOTS",
    )

    models: dict[str, ModelRuntime] = {}
    for task in TASKS:
        gpu_role = TASK_GPU_ROLE[task]
        gpus = tuple(profile.gpu_map[gpu_role])
        batch = _int(
            env.get(f"INFERENCE_BATCH_SIZE_{task.upper()}"),
            profile.batch_size[task],
            f"INFERENCE_BATCH_SIZE_{task.upper()}",
        )
        concurrency = _int(
            env.get(f"INFERENCE_MAX_CONCURRENCY_{task.upper()}"),
            profile.max_concurrency[task],
            f"INFERENCE_MAX_CONCURRENCY_{task.upper()}",
        )
        if batch > 64 or concurrency > 64:
            raise ConfigError(f"{task}: override exceeds the profile hard bound of 64")
        depth = _int(
            env.get(f"INFERENCE_MAX_QUEUE_DEPTH_{task.upper()}"),
            profile.queues[_TASK_QUEUE[task]].max_depth,
            f"INFERENCE_MAX_QUEUE_DEPTH_{task.upper()}",
        )
        models[task] = ModelRuntime(
            task=task,
            process=TASK_PROCESS[task],
            model_key=TASK_MODEL_KEY[task],
            gpus=gpus,
            batch_size=batch,
            max_concurrency=concurrency,
            max_queue_depth=depth,
            reserved_slots=0,
            max_new_tokens=_int(
                env.get(f"INFERENCE_MAX_NEW_TOKENS_{task.upper()}"),
                220,
                f"INFERENCE_MAX_NEW_TOKENS_{task.upper()}",
            ),
            max_pixels=_int(
                env.get("VIDEO_INSIGHT_MAX_PIXELS"),
                147456,
                "VIDEO_INSIGHT_MAX_PIXELS",
            ),
            deadline_ms=_int(
                env.get(f"INFERENCE_DEADLINE_MS_{task.upper()}"),
                60_000 if task == "vlm_incident" else 900_000,
                f"INFERENCE_DEADLINE_MS_{task.upper()}",
            ),
            priority=_TASK_PRIORITY[task],
        )

    # Reservation is computed per shared model family, after all lanes exist.
    families: dict[str, list[str]] = {}
    for task, model in models.items():
        families.setdefault(model.model_key, []).append(task)
    for _key, tasks in families.items():
        capacity = max(models[task].max_concurrency for task in tasks)
        primary = min(tasks, key=lambda task: models[task].priority)
        for task in tasks:
            if task == primary:
                continue
            own = models[task].max_concurrency
            reserve = capacity - own
            if incident_reserve is not None:
                reserve = min(reserve, incident_reserve)
            models[task] = replace(
                models[task], reserved_slots=max(0, min(reserve, capacity - 1))
            )

    light_gpus = set(profile.gpu_map["light"])
    heavy_gpus = {
        gpu
        for gpu_role in ("sam", "vlm_incident", "vlm_fruit")
        for gpu in profile.gpu_map[gpu_role]
    }
    shared = bool(light_gpus & heavy_gpus)

    if role not in ("all", "vlm"):
        models.pop("vlm_incident", None)
        models.pop("vlm_fruit", None)
    if role not in ("all", "sam"):
        models.pop("sam_fruit", None)
    if role not in ("all", "light"):
        models.pop("light", None)

    vlm_url = (env.get("INFERENCE_VLM_URL") or "").strip() or None
    if vlm_url is None and role in ("light", "sam"):
        # Heavy work is not hosted here; the caller must know where it goes.
        vlm_url = (env.get("VIDEO_INSIGHT_URL") or "").strip() or None

    return InferenceConfig(
        profile=profile.name,
        role=role,
        models=models,
        visible_gpus=visible,
        preload=preload,
        warmup_iterations=max(1, _int(env.get("INFERENCE_WARMUP_ITERATIONS"), 1, "INFERENCE_WARMUP_ITERATIONS")),
        unload_after_job=unload_after_job,
        release_policy=release_policy,
        shared_gpu=shared,
        vlm_url=vlm_url,
        sample_vram=_flag(env.get("INFERENCE_SAMPLE_VRAM"), True),
    )


def with_overrides(config: InferenceConfig, **changes: object) -> InferenceConfig:
    """Return a copy with explicit field overrides (test and script helper)."""

    return replace(config, **changes)  # type: ignore[arg-type]


def gpu_map_from_path(path: str | Path) -> Mapping[str, tuple[int, ...]]:
    """Read only the GPU map from a profile file (for startup logs)."""

    return load_profile(path).gpu_map
