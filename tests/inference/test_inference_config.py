"""The GPU map and caps come from config, never from code (S6)."""

from __future__ import annotations

import pytest

from app.inference.config import ConfigError, load_inference_config
from app.inference.testing import inference_config as make_config


def test_gpu_map_splits_light_and_heavy():
    config = make_config()
    assert config.models["light"].gpus == (0,)
    assert config.models["sam_fruit"].gpus == (1,)
    assert config.models["vlm_incident"].gpus == (1,)
    assert config.models["vlm_fruit"].gpus == (1,)
    assert config.shared_gpu is False


def test_caps_come_from_profile():
    config = make_config()
    light = config.models["light"]
    assert light.batch_size == 16
    assert light.max_concurrency == 4
    incident = config.models["vlm_incident"]
    assert incident.batch_size == 1
    assert incident.max_concurrency == 2
    assert incident.deadline_ms == 60_000


def test_fruit_lane_reserves_incident_capacity():
    config = make_config()
    incident = config.models["vlm_incident"]
    fruit = config.models["vlm_fruit"]
    assert incident.reserved_slots == 0
    assert fruit.reserved_slots == incident.max_concurrency - fruit.max_concurrency


def test_env_override_tightens_but_cannot_exceed_hard_bound():
    tight = make_config(INFERENCE_MAX_CONCURRENCY_VLM_INCIDENT="1")
    assert tight.models["vlm_incident"].max_concurrency == 1
    with pytest.raises(ConfigError):
        make_config(INFERENCE_BATCH_SIZE_LIGHT="128")


def test_per_job_unload_requires_explicit_sequential_policy():
    config = make_config(INFERENCE_UNLOAD_AFTER_JOB="true")
    assert config.release_policy == "sequential_release"
    assert config.unload_after_job is True
    # Sequential mode is lazy: a startup preload would defeat the point.
    assert config.preload is False
    assert make_config().release_policy == "resident"
    with pytest.raises(ConfigError):
        make_config(INFERENCE_RELEASE_POLICY="sometimes")


def test_sequential_release_is_refused_for_light_role():
    with pytest.raises(ConfigError):
        make_config(INFERENCE_ROLE="light", INFERENCE_RELEASE_POLICY="sequential_release")


def test_process_env_pins_devices_relative_to_visible_set():
    host = make_config()
    assert host.process_env("vlm") == {"CUDA_VISIBLE_DEVICES": "1"}
    assert host.process_env("light") == {"CUDA_VISIBLE_DEVICES": "0"}
    single = load_inference_config({"INFERENCE_GPU_IDS": "1", "INFERENCE_ROLE": "vlm"})
    assert single.process_env("vlm") == {"CUDA_VISIBLE_DEVICES": "0"}


def test_role_filters_tasks_without_dropping_others():
    light_only = make_config(INFERENCE_ROLE="light")
    assert tuple(light_only.models) == ("light",)
    assert light_only.model_keys() == ("yolo",)


def test_single_gpu_profile_reports_shared_gpu():
    config = load_inference_config(
        {"INFERENCE_GPU_IDS": "0", "VIDEO_ANALYTICS_PROFILE": "1x48gb"}
    )
    assert config.shared_gpu is True


def test_unknown_task_and_profile_fail_loudly():
    config = make_config()
    with pytest.raises(ConfigError):
        config.model("nope")
    with pytest.raises(ConfigError):
        load_inference_config({"VIDEO_ANALYTICS_PROFILE": "nope.yaml"})


def test_status_exposes_gpu_map_and_caps():
    status = make_config().status()
    assert status["profile"] == "2x84gb"
    assert status["models"]["vlm_incident"]["reserved_slots"] == 0
    assert status["models"]["vlm_fruit"]["gpus"] == [1]
