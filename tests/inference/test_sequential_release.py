"""Sequential release: one heavy model in VRAM at a time (local weak GPU).

Resident stays the default; these tests cover the explicit opt-in only.
"""

from __future__ import annotations

import threading

import pytest

from app.inference.backend import LocalBackend
from app.inference.config import load_inference_config
from app.inference.testing import FakeAdapter


def _config(policy: str | None = None):
    env = {"INFERENCE_GPU_IDS": "0,1", "INFERENCE_ROLE": "vlm"}
    if policy is not None:
        env["INFERENCE_RELEASE_POLICY"] = policy
    return load_inference_config(env)


def sequential_config():
    return _config("sequential_release")


def test_each_job_loads_and_unloads_before_the_next():
    adapter = FakeAdapter(task="vlm", duration_ms=0)
    backend = LocalBackend(sequential_config(), {"vlm": adapter})
    backend.start()
    try:
        for _ in range(3):
            backend.submit("vlm_incident", "interpret", {"frames": [1]})
        assert adapter.jobs == 3
        assert adapter.loads == 3
        assert adapter.unloads == 3
        # Nothing is resident between jobs, but the service still accepts work.
        assert backend.registry.is_ready() is False
        assert backend.ready() is True
    finally:
        backend.stop()
    assert backend.registry.total_unloads() == 3


def test_failed_job_still_releases_vram():
    adapter = FakeAdapter(task="vlm", duration_ms=0)
    backend = LocalBackend(sequential_config(), {"vlm": adapter})
    backend.start()
    try:
        with pytest.raises(RuntimeError):
            backend.submit("vlm_incident", "fail", {"frames": [1]})
        assert adapter.loads == 1
        assert adapter.unloads == 1
        assert backend.registry.is_ready() is False
    finally:
        backend.stop()


def test_concurrent_jobs_never_share_or_unload_hot_weights():
    adapter = FakeAdapter(task="vlm", duration_ms=2)
    backend = LocalBackend(sequential_config(), {"vlm": adapter})
    backend.start()

    errors: list[BaseException] = []

    def run() -> None:
        try:
            backend.submit("vlm_incident", "interpret", {"frames": [1]})
        except BaseException as exc:  # noqa: BLE001 - surface in the assertion
            errors.append(exc)

    try:
        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert errors == []
        assert adapter.jobs == 2
        assert adapter.loads == 2
        assert adapter.unloads == 2
        # Serialized submit means the model never ran two jobs at once.
        assert adapter.peak_jobs == 1
    finally:
        backend.stop()


def test_resident_policy_is_unchanged_by_default():
    config = _config()
    adapter = FakeAdapter(task="vlm", duration_ms=0)
    backend = LocalBackend(config, {"vlm": adapter})
    backend.start()
    try:
        backend.submit("vlm_incident", "interpret", {"frames": [1]})
        backend.submit("vlm_incident", "interpret", {"frames": [1]})
        assert config.release_policy == "resident"
        assert adapter.loads == 1
        assert adapter.unloads == 0
    finally:
        backend.stop()
