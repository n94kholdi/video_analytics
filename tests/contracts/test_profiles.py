"""Capacity profiles load from YAML without any code change."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from app.core.profiles import (
    ProfileError,
    PROFILES_DIR,
    list_profiles,
    load_profile,
)


PROFILE_NAMES = ("2x84gb", "1x48gb", "degraded")


def profile_data(name: str) -> dict:
    return yaml.safe_load((PROFILES_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_loads_by_name_and_relative_path(name: str) -> None:
    direct = load_profile(PROFILES_DIR / f"{name}.yaml")
    relative = load_profile(f"configs/profiles/{name}.yaml")
    assert direct == relative
    assert direct.name == name


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_has_every_capacity_key(name: str) -> None:
    profile = load_profile(f"{name}.yaml")
    assert profile.gpu_map
    assert 0.01 <= profile.light_fps <= 10.0
    assert profile.max_cameras >= 1
    assert set(profile.batch_size) == {"light", "sam_fruit", "vlm_incident", "vlm_fruit"}
    assert set(profile.max_concurrency) == set(profile.batch_size)
    assert set(profile.queues) == {
        "q.rt.light",
        "q.sam.fruit",
        "q.vlm.incident",
        "q.vlm.fruit",
        "q.postprocess",
    }
    assert profile.artifact.evidence_window_seconds >= 0
    assert profile.retention.event_db_days >= 1
    for queue in profile.queues.values():
        assert queue.max_depth > 0
        assert queue.ttl_ms > 0
        assert queue.drop_policy in {"oldest", "expired", "dlq"}


def test_two_gpu_profile_pins_light_to_gpu_zero() -> None:
    profile = load_profile("2x84gb.yaml")
    assert profile.gpu_map["light"] == (0,)
    assert profile.gpu_map["sam"] == (1,)
    assert profile.gpu_map["vlm_incident"] == (1,)
    assert profile.gpu_map["vlm_fruit"] == (1,)


def test_degraded_profile_keeps_light_and_trigger_only() -> None:
    profile = load_profile("degraded.yaml")
    assert profile.pipelines.light is True
    assert profile.pipelines.incident_trigger is True
    assert profile.pipelines.incident_periodic is False
    assert profile.pipelines.sam_fruit is False
    assert profile.pipelines.vlm_fruit is False
    assert profile.light_fps <= 0.5


def test_single_gpu_profile_shares_one_device() -> None:
    profile = load_profile("1x48gb.yaml")
    assert profile.gpu_map["light"] == (0,)
    assert profile.gpu_map["sam"] == (0,)
    assert profile.pipelines.vlm_fruit is False
    assert profile.max_cameras <= 120


@pytest.mark.parametrize("name", PROFILE_NAMES)
def test_profile_is_immutable(name: str) -> None:
    profile = load_profile(f"{name}.yaml")
    with pytest.raises(FrozenInstanceError):
        profile.light_fps = 99.0  # type: ignore[misc]


def test_list_profiles_reports_available_files() -> None:
    assert set(list_profiles()) >= set(PROFILE_NAMES)


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "2x84gb.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["unexpected"] = 1
    with pytest.raises(ProfileError, match="unknown keys"):
        load_profile(_write(tmp_path, data))


def test_missing_key_is_rejected(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    del data["queues"]
    with pytest.raises(ProfileError, match="missing keys"):
        load_profile(_write(tmp_path, data))


def test_invalid_fps_is_rejected(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["light_fps"] = 0
    with pytest.raises(ProfileError, match="light_fps"):
        load_profile(_write(tmp_path, data))


def test_light_pipeline_cannot_be_disabled(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["pipelines"]["light"] = False
    with pytest.raises(ProfileError, match="pipelines.light"):
        load_profile(_write(tmp_path, data))


def test_unbounded_queue_is_rejected(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["queues"]["q.rt.light"]["max_depth"] = 0
    with pytest.raises(ProfileError, match="max_depth"):
        load_profile(_write(tmp_path, data))


def test_realtime_queue_cannot_retry(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["queues"]["q.rt.light"]["retry"] = 1
    with pytest.raises(ProfileError, match="q.rt.light.retry"):
        load_profile(_write(tmp_path, data))


def test_dlq_requires_retry(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["queues"]["q.postprocess"]["retry"] = 0
    with pytest.raises(ProfileError, match="dlq"):
        load_profile(_write(tmp_path, data))


def test_skipped_frame_storage_is_forbidden(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["artifact_policy"]["store_skipped_frames"] = True
    with pytest.raises(ProfileError, match="store_skipped_frames"):
        load_profile(_write(tmp_path, data))


def test_name_must_match_file_stem(tmp_path: Path) -> None:
    data = profile_data("2x84gb")
    data["name"] = "other"
    with pytest.raises(ProfileError, match="file stem"):
        load_profile(_write(tmp_path, data))


def test_unknown_profile_path_is_rejected() -> None:
    with pytest.raises(ProfileError, match="profile not found"):
        load_profile("does-not-exist.yaml")
