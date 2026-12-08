"""Runtime: deadlines, admission errors, and incident priority under fruit load."""

from __future__ import annotations

import threading

import pytest

from app.inference.backend import LocalBackend
from app.inference.runtime import InferenceTimeout, InferenceUnavailable
from app.inference.testing import FakeAdapter, FakeVram, inference_config


def build(adapter: FakeAdapter, **env: str) -> LocalBackend:
    config = inference_config(INFERENCE_ROLE="vlm", **env)
    backend = LocalBackend(config, {"vlm": adapter})
    backend.start()
    return backend


def test_incident_p95_under_fruit_load_stays_in_budget():
    vram = FakeVram()
    backend = build(FakeAdapter(task="vlm", duration_ms=2, vram=vram))
    errors: list[BaseException] = []

    def fruit_worker() -> None:
        for _ in range(50):
            try:
                backend.submit("vlm_fruit", "interpret", {"frames": [1]})
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

    threads = [threading.Thread(target=fruit_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    incident_waits: list[float] = []
    try:
        for _ in range(20):
            result = backend.submit("vlm_incident", "interpret", {"frames": [1]})
            assert result["task"] == "vlm"
        incident_waits = backend.service.status()["task_waits"]["vlm_incident"]
    finally:
        for thread in threads:
            thread.join()
        backend.stop()
    assert not errors
    assert incident_waits["samples"] >= 20
    assert incident_waits["p95_ms"] < 1000.0


def test_deadline_produces_timeout_not_a_hang():
    backend = build(FakeAdapter(task="vlm", duration_ms=200))
    try:
        with pytest.raises(InferenceTimeout):
            backend.submit("vlm_incident", "interpret", {}, timeout_s=0.01)
    finally:
        backend.stop()


def test_closed_model_rejects_with_unavailable():
    backend = build(FakeAdapter(task="vlm", duration_ms=0))
    backend.service.gates.close()
    try:
        with pytest.raises(InferenceUnavailable):
            backend.submit("vlm_incident", "interpret", {})
    finally:
        backend.stop()


def test_failed_job_is_counted_and_does_not_stop_the_service():
    backend = build(FakeAdapter(task="vlm", duration_ms=0))
    try:
        with pytest.raises(RuntimeError):
            backend.submit("vlm_incident", "fail", {})
        assert backend.submit("vlm_incident", "interpret", {})["task"] == "vlm"
        status = backend.service.status()
        assert status["failed"] == 1
        assert status["completed"] == 1
    finally:
        backend.stop()


def test_gate_enforces_profile_batch_and_concurrency():
    backend = build(FakeAdapter(task="vlm", duration_ms=1))
    try:
        for _ in range(10):
            backend.submit("vlm_incident", "interpret", {})
    finally:
        backend.stop()
    gates = backend.service.status()["gates"]["vlm"]
    assert gates["max_batch_seen"] <= backend.config.models["vlm_incident"].batch_size
    assert gates["peak_inflight"] <= gates["max_concurrency"]
