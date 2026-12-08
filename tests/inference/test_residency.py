"""Residency: load once, warm up once, never unload after a job (S6)."""

from __future__ import annotations

import pytest

from app.inference.backend import LocalBackend
from app.inference.residency import ResidencyError, ResidentRegistry, VramTrace
from app.inference.testing import FakeAdapter, FakeVram, inference_config


def test_models_load_once_and_warm_before_ready():
    adapter = FakeAdapter(task="vlm", load_ms=1, warmup_ms=1)
    registry = ResidentRegistry()
    registry.register(adapter)
    assert registry.is_ready() is False
    registry.load_all(warmup_iterations=2)
    assert registry.is_ready() is True
    assert adapter.loads == 1
    registry.load_all(warmup_iterations=2)
    assert adapter.loads == 1


def test_thousand_jobs_do_not_unload_or_leak():
    config = inference_config(INFERENCE_ROLE="vlm")
    vram = FakeVram(base_mb=3072.0)
    adapter = FakeAdapter(task="vlm", duration_ms=0, vram=vram)
    backend = LocalBackend(config, {"vlm": adapter})
    backend.start()
    try:
        for _ in range(1000):
            backend.submit("vlm_incident", "interpret", {"frames": [1]})
    finally:
        backend.stop()
    assert adapter.loads == 1
    assert adapter.jobs == 1000
    # stop() is the only unload; no job path reached it.
    assert adapter.unloads == 1
    assert vram.used_mb == 3072.0
    assert backend.registry.total_unloads() == 1


def test_per_job_unload_reason_is_rejected():
    registry = ResidentRegistry()
    adapter = FakeAdapter(task="vlm")
    registry.register(adapter)
    registry.load_all()
    with pytest.raises(ResidencyError):
        registry.unload("vlm", reason="job")
    assert registry.is_ready() is True
    assert registry.unload("vlm", reason="maintenance") is True
    assert registry.is_ready() is False


def test_leak_is_detected_when_a_model_really_grows():
    vram = FakeVram(base_mb=2048.0, per_job_mb=0.5)
    adapter = FakeAdapter(task="vlm", duration_ms=0, vram=vram)
    config = inference_config(INFERENCE_ROLE="vlm")
    backend = LocalBackend(config, {"vlm": adapter})
    backend.start()
    try:
        for _ in range(200):
            backend.submit("vlm_incident", "interpret", {})
    finally:
        backend.stop()
    trace = VramTrace()
    trace.samples = [
        type("S", (), {"ts": float(i), "gpu": 0, "used_mb": 2048.0 + 0.5 * i, "total_mb": 84000.0, "util_pct": 0.0, "temperature_c": 40.0})()
        for i in range(300)
    ]
    verdict = trace.verdict(growth_mb=1.0, window=100)
    assert verdict["growth_within_budget"] is False


def test_vram_trace_reports_unavailable_without_samples():
    assert VramTrace().verdict()["available"] is False
