"""Per-camera breaker: isolation, half-open probe, and recoverable open state."""

from __future__ import annotations

from app.observability.circuit import (
    BreakerConfig,
    BreakerRegistry,
    CircuitBreaker,
    CLOSED,
    HALF_OPEN,
    OPEN,
)


def build(clock, **overrides) -> CircuitBreaker:
    config = BreakerConfig(
        failure_threshold=overrides.get("failure_threshold", 3),
        open_seconds=overrides.get("open_seconds", 10.0),
        jitter_ratio=0.0,
    )
    return CircuitBreaker("cam-1", config=config, clock=clock, jitter=lambda: 0.5)


def test_breaker_opens_after_threshold_and_blocks_traffic(clock) -> None:
    breaker = build(clock)
    assert breaker.state == CLOSED
    for _ in range(2):
        breaker.record_failure()
    assert breaker.state == CLOSED
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == OPEN
    assert breaker.allow() is False
    assert breaker.snapshot()["opens_total"] == 1


def test_breaker_half_open_allows_one_probe_then_closes_on_success(clock) -> None:
    breaker = build(clock, open_seconds=10.0)
    for _ in range(3):
        breaker.record_failure()
    assert breaker.allow() is False
    clock.advance(10.0)
    assert breaker.allow() is True
    assert breaker.state == HALF_OPEN
    assert breaker.allow() is False  # one probe at a time
    breaker.record_success()
    assert breaker.state == CLOSED
    assert breaker.allow() is True


def test_half_open_failure_reopens_with_new_cooldown(clock) -> None:
    breaker = build(clock, open_seconds=10.0)
    for _ in range(3):
        breaker.record_failure()
    clock.advance(10.0)
    assert breaker.allow() is True
    breaker.record_failure()
    assert breaker.state == OPEN
    assert breaker.snapshot()["opens_total"] == 2
    assert breaker.allow() is False


def test_jitter_stays_within_configured_spread(clock) -> None:
    breaker = CircuitBreaker(
        "cam-jitter",
        config=BreakerConfig(failure_threshold=1, open_seconds=10.0, jitter_ratio=0.2),
        clock=clock,
        jitter=lambda: 0.0,
    )
    assert breaker.cooldown_seconds() == 8.0
    breaker = CircuitBreaker(
        "cam-jitter-2",
        config=BreakerConfig(failure_threshold=1, open_seconds=10.0, jitter_ratio=0.2),
        clock=clock,
        jitter=lambda: 1.0,
    )
    assert breaker.cooldown_seconds() == 12.0


def test_one_camera_breaker_never_touches_another(clock) -> None:
    registry = BreakerRegistry(config=BreakerConfig(failure_threshold=2, jitter_ratio=0.0))
    broken = registry.for_camera("cam-a", clock=clock, jitter=lambda: 0.5)
    healthy = registry.for_camera("cam-b", clock=clock, jitter=lambda: 0.5)
    for _ in range(2):
        broken.record_failure()
    assert broken.state == OPEN
    assert healthy.state == CLOSED
    assert healthy.allow() is True
    assert [item["name"] for item in registry.snapshots()] == ["cam-a", "cam-b"]
