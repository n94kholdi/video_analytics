"""Config-driven capacity profiles.

The loader is additive: nothing calls it at startup yet, so existing behavior is
unchanged. Each profile is validated strictly; an unknown or missing key is an
error, not a silent default.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILES_DIR = PROJECT_ROOT / "configs" / "profiles"

_PROFILE_KEYS = {
    "name",
    "description",
    "gpu_map",
    "light_fps",
    "max_cameras",
    "batch_size",
    "max_concurrency",
    "queues",
    "pipelines",
    "artifact_policy",
    "retention",
}
_GPU_ROLES = {"light", "sam", "vlm_incident", "vlm_fruit"}
_TASK_ROLES = {"light", "sam_fruit", "vlm_incident", "vlm_fruit"}
_PIPELINE_KEYS = {
    "light",
    "incident_periodic",
    "incident_trigger",
    "sam_fruit",
    "vlm_fruit",
}
_QUEUE_KEYS = {"priority", "max_depth", "ttl_ms", "drop_policy", "retry"}
_QUEUE_NAMES = {
    "q.rt.light",
    "q.sam.fruit",
    "q.vlm.incident",
    "q.vlm.fruit",
    "q.postprocess",
}
_ARTIFACT_KEYS = {
    "store_fruit_processed",
    "store_human_events",
    "store_skipped_frames",
    "evidence_window_seconds",
}
_RETENTION_KEYS = {"fruit_days", "human_event_days", "event_db_days", "evidence_hours"}
_ALLOWED_PRIORITIES = {0, 10, 20, 30, 50}
_DROP_POLICIES = {"oldest", "expired", "dlq"}


class ProfileError(ValueError):
    """Raised when a capacity profile is missing, malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class QueueProfile:
    name: str
    priority: int
    max_depth: int
    ttl_ms: int
    drop_policy: str
    retry: int


@dataclass(frozen=True, slots=True)
class PipelineProfile:
    light: bool
    incident_periodic: bool
    incident_trigger: bool
    sam_fruit: bool
    vlm_fruit: bool

    @property
    def heavy_enabled(self) -> bool:
        return any(
            (self.incident_periodic, self.incident_trigger, self.sam_fruit, self.vlm_fruit)
        )


@dataclass(frozen=True, slots=True)
class ArtifactPolicy:
    store_fruit_processed: bool
    store_human_events: bool
    store_skipped_frames: bool
    evidence_window_seconds: int


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    fruit_days: int
    human_event_days: int
    event_db_days: int
    evidence_hours: int


@dataclass(frozen=True, slots=True)
class CapacityProfile:
    name: str
    description: str
    gpu_map: Mapping[str, tuple[int, ...]]
    light_fps: float
    max_cameras: int
    batch_size: Mapping[str, int]
    max_concurrency: Mapping[str, int]
    queues: Mapping[str, QueueProfile]
    pipelines: PipelineProfile
    artifact: ArtifactPolicy
    retention: RetentionPolicy
    source_path: Path


def _fail(message: str) -> "ProfileError":
    return ProfileError(message)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{label} must be a mapping")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise _fail(f"{label} missing keys: {sorted(missing)}")
    if unknown:
        raise _fail(f"{label} unknown keys: {sorted(unknown)}")


def _int(value: object, label: str, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(f"{label} must be an integer")
    if not low <= value <= high:
        raise _fail(f"{label} must be between {low} and {high}")
    return value


def _bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(f"{label} must be a boolean")
    return value


def _float(value: object, label: str, *, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"{label} must be a number")
    parsed = float(value)
    if not low <= parsed <= high:
        raise _fail(f"{label} must be between {low} and {high}")
    return parsed


def _queue(name: str, raw: object) -> QueueProfile:
    data = _mapping(raw, f"queues.{name}")
    _exact_keys(data, _QUEUE_KEYS, f"queues.{name}")
    priority = _int(data["priority"], f"queues.{name}.priority", low=0, high=100)
    if priority not in _ALLOWED_PRIORITIES:
        raise _fail(f"queues.{name}.priority must be one of {sorted(_ALLOWED_PRIORITIES)}")
    drop_policy = data["drop_policy"]
    if drop_policy not in _DROP_POLICIES:
        raise _fail(f"queues.{name}.drop_policy must be one of {sorted(_DROP_POLICIES)}")
    retry = _int(data["retry"], f"queues.{name}.retry", low=0, high=10)
    if drop_policy == "dlq" and retry == 0:
        raise _fail(f"queues.{name}: dlq drop_policy requires retry > 0")
    return QueueProfile(
        name=name,
        priority=priority,
        max_depth=_int(data["max_depth"], f"queues.{name}.max_depth", low=1, high=100_000),
        ttl_ms=_int(data["ttl_ms"], f"queues.{name}.ttl_ms", low=1, high=3_600_000),
        drop_policy=str(drop_policy),
        retry=retry,
    )


def _build(
    data: Mapping[str, Any], source_path: Path
) -> tuple[CapacityProfile, int]:
    _exact_keys(data, _PROFILE_KEYS, "profile")

    name = data["name"]
    if not isinstance(name, str) or not name:
        raise _fail("name must be a non-empty string")
    if name != source_path.stem:
        raise _fail(f"name '{name}' must match file stem '{source_path.stem}'")
    description = data["description"]
    if not isinstance(description, str) or not description:
        raise _fail("description must be a non-empty string")

    gpu_map_raw = _mapping(data["gpu_map"], "gpu_map")
    _exact_keys(gpu_map_raw, _GPU_ROLES, "gpu_map")
    gpu_map: dict[str, tuple[int, ...]] = {}
    seen_gpus: set[int] = set()
    for role, raw_ids in gpu_map_raw.items():
        if not isinstance(raw_ids, list) or not raw_ids:
            raise _fail(f"gpu_map.{role} must be a non-empty list")
        ids = tuple(
            _int(item, f"gpu_map.{role}", low=0, high=15) for item in raw_ids
        )
        if len(set(ids)) != len(ids):
            raise _fail(f"gpu_map.{role} contains duplicate gpu ids")
        gpu_map[role] = ids
        seen_gpus.update(ids)

    light_fps = _float(data["light_fps"], "light_fps", low=0.01, high=10.0)
    max_cameras = _int(data["max_cameras"], "max_cameras", low=1, high=4000)

    batch_raw = _mapping(data["batch_size"], "batch_size")
    _exact_keys(batch_raw, _TASK_ROLES, "batch_size")
    batch_size = {
        role: _int(raw, f"batch_size.{role}", low=1, high=64)
        for role, raw in batch_raw.items()
    }

    concurrency_raw = _mapping(data["max_concurrency"], "max_concurrency")
    _exact_keys(concurrency_raw, _TASK_ROLES, "max_concurrency")
    max_concurrency = {
        role: _int(raw, f"max_concurrency.{role}", low=1, high=64)
        for role, raw in concurrency_raw.items()
    }

    queues_raw = _mapping(data["queues"], "queues")
    _exact_keys(queues_raw, _QUEUE_NAMES, "queues")
    queues = {queue_name: _queue(queue_name, raw) for queue_name, raw in queues_raw.items()}
    if queues["q.rt.light"].retry > 0:
        raise _fail("queues.q.rt.light.retry must be 0: old frames are discarded")

    pipelines_raw = _mapping(data["pipelines"], "pipelines")
    _exact_keys(pipelines_raw, _PIPELINE_KEYS, "pipelines")
    pipelines = PipelineProfile(
        **{key: _bool(raw, f"pipelines.{key}") for key, raw in pipelines_raw.items()}
    )
    if not pipelines.light:
        raise _fail("pipelines.light must stay enabled in every profile")

    artifact_raw = _mapping(data["artifact_policy"], "artifact_policy")
    _exact_keys(artifact_raw, _ARTIFACT_KEYS, "artifact_policy")
    artifact = ArtifactPolicy(
        store_fruit_processed=_bool(
            artifact_raw["store_fruit_processed"], "artifact_policy.store_fruit_processed"
        ),
        store_human_events=_bool(
            artifact_raw["store_human_events"], "artifact_policy.store_human_events"
        ),
        store_skipped_frames=_bool(
            artifact_raw["store_skipped_frames"], "artifact_policy.store_skipped_frames"
        ),
        evidence_window_seconds=_int(
            artifact_raw["evidence_window_seconds"],
            "artifact_policy.evidence_window_seconds",
            low=0,
            high=600,
        ),
    )
    if artifact.store_skipped_frames:
        raise _fail("artifact_policy.store_skipped_frames must stay false")

    retention_raw = _mapping(data["retention"], "retention")
    _exact_keys(retention_raw, _RETENTION_KEYS, "retention")
    retention = RetentionPolicy(
        fruit_days=_int(retention_raw["fruit_days"], "retention.fruit_days", low=1, high=3650),
        human_event_days=_int(
            retention_raw["human_event_days"], "retention.human_event_days", low=1, high=3650
        ),
        event_db_days=_int(
            retention_raw["event_db_days"], "retention.event_db_days", low=1, high=3650
        ),
        evidence_hours=_int(
            retention_raw["evidence_hours"], "retention.evidence_hours", low=1, high=8760
        ),
    )

    gpu_count = len(seen_gpus)

    return CapacityProfile(
        name=name,
        description=description,
        gpu_map=gpu_map,
        light_fps=light_fps,
        max_cameras=max_cameras,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        queues=queues,
        pipelines=pipelines,
        artifact=artifact,
        retention=retention,
        source_path=source_path,
    ), gpu_count


def resolve_profile_path(path: str | Path) -> Path:
    """Resolve a profile path relative to the project root or profiles dir."""

    candidate = Path(path)
    if candidate.is_absolute():
        if not candidate.is_file():
            raise _fail(f"profile not found: {candidate}")
        return candidate
    for base in (PROJECT_ROOT, PROFILES_DIR):
        resolved = base / candidate
        if resolved.is_file():
            return resolved
    raise _fail(f"profile not found: {path}")


def load_profile(path: str | Path) -> CapacityProfile:
    """Load and strictly validate one capacity profile."""

    resolved = resolve_profile_path(path)
    try:
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise _fail(f"profile yaml invalid: {resolved}: {exc}") from exc
    data = _mapping(raw, "profile")
    profile, gpu_count = _build(data, resolved)
    if gpu_count == 1 and len(profile.gpu_map["light"]) != 1:
        raise _fail("single-GPU profile must map light to one gpu")
    return profile


def list_profiles() -> tuple[str, ...]:
    """Return available profile names (file stems), sorted."""

    if not PROFILES_DIR.is_dir():
        return ()
    return tuple(sorted(item.stem for item in PROFILES_DIR.glob("*.yaml")))
