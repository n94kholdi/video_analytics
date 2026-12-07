"""Queue test fixtures. All clocks are fake; no test depends on wall time."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest

from app.contracts.schemas import QueueName
from app.queue.memory import InMemoryBroker
from app.queue.metrics import QueueMetricsRegistry
from app.queue.specs import QueueSpec, default_specs
from app.queue.testing import FakeClock


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def registry() -> QueueMetricsRegistry:
    return QueueMetricsRegistry()


@pytest.fixture
def broker_factory(clock: FakeClock, registry: QueueMetricsRegistry) -> Callable[..., InMemoryBroker]:
    def build(overrides: Mapping[QueueName, Mapping[str, Any]] | None = None) -> InMemoryBroker:
        base = default_specs(environ={})
        specs: dict[QueueName, QueueSpec] = {
            name: spec.with_overrides(**dict((overrides or {}).get(name, {})))
            for name, spec in base.items()
        }
        return InMemoryBroker(specs, registry=registry, clock=clock)

    return build
