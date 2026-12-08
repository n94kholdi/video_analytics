"""Fruit sampler fixtures. Time is injected; nothing sleeps on wall clock."""

from __future__ import annotations

import pytest

from app.fruit.settings import FruitSettings
from app.fruit.testing import FakeClock, build_harness


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def settings() -> FruitSettings:
    return FruitSettings(
        enabled=True,
        backend="memory",
        sweep_interval_seconds=15.0,
        max_claims_per_tick=16,
        jitter_ratio=0.1,
        jitter_window_seconds=60.0,
        max_in_flight=4,
        stage_timeout_seconds=300.0,
        stale_after_seconds=900.0,
        max_attempts=2,
        manual_reserved_slots=1,
        manual_jobs_per_minute=10,
    )


@pytest.fixture
def harness(clock: FakeClock, settings: FruitSettings):
    return build_harness(clock, settings)
