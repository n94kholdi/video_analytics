"""Inference test fixtures. No GPU and no torch are required."""

from __future__ import annotations

import pytest

from app.inference.config import InferenceConfig, load_inference_config
from app.inference.testing import FakeAdapter, FakeVram


def make_config(**env: str) -> InferenceConfig:
    overrides = {"INFERENCE_GPU_IDS": "0,1"}
    overrides.update(env)
    return load_inference_config(overrides)


@pytest.fixture
def config() -> InferenceConfig:
    return make_config(INFERENCE_ROLE="vlm")


@pytest.fixture
def fake_vram() -> FakeVram:
    return FakeVram()


@pytest.fixture
def vlm_adapter(fake_vram: FakeVram) -> FakeAdapter:
    return FakeAdapter(task="vlm", duration_ms=2, vram=fake_vram)
