"""Scheduler test fixtures. Time is injected; no test sleeps on wall clock."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import pytest

from app.scheduler.metrics import SchedulerMetrics
from app.scheduler.service import Scheduler
from app.scheduler.settings import SchedulerSettings
from app.scheduler.store import InMemoryLeaseStore, SqlLeaseStore


class FakeClock:
    def __init__(self, start: float = 1_760_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def settings() -> SchedulerSettings:
    return SchedulerSettings(
        enabled=True,
        backend="memory",
        owner_id="owner-test",
        lease_seconds=30.0,
        heartbeat_seconds=10.0,
        tick_interval_seconds=1.0,
        jitter_window_seconds=60.0,
        jitter_ratio=0.1,
        max_in_flight=4,
        max_claims_per_tick=128,
        job_timeout_seconds=300.0,
        max_attempts=3,
    )


@pytest.fixture
def store() -> InMemoryLeaseStore:
    return InMemoryLeaseStore()


@pytest.fixture
def recorder() -> list[str]:
    return []


@pytest.fixture
def scheduler_factory(
    clock: FakeClock, settings: SchedulerSettings
) -> Callable[..., Scheduler]:
    def build(
        store: Any = None,
        *,
        handler: Callable[[Any], None] | None = None,
        metrics: SchedulerMetrics | None = None,
        pool_caps: Mapping[str, int] | None = None,
        **overrides: Any,
    ) -> Scheduler:
        if overrides:
            settings_copy = replace(settings, **overrides)
        else:
            settings_copy = settings
        return Scheduler(
            store if store is not None else InMemoryLeaseStore(),
            settings_copy,
            handler,
            clock=clock,
            metrics=metrics or SchedulerMetrics(settings_copy.owner_id),
            pool_caps=pool_caps,
        )

    return build


@pytest.fixture
def sqlite_store(tmp_path: Any) -> SqlLeaseStore:
    store = SqlLeaseStore(str(tmp_path / "scheduler.sqlite3"), auto_schema=True)
    yield store
    store.close()
