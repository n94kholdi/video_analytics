"""Unit tests for the ordered degradation ladder."""

from __future__ import annotations

import pytest

from app.degradation.ladder import (
    LEVEL_MAX,
    LadderConfigError,
    LadderEngine,
    LadderThresholds,
    STEPS,
    WorkloadShape,
)


def fast(**overrides) -> LadderThresholds:
    base = dict(
        queue_sustain_seconds=1.0,
        light_sustain_seconds=1.0,
        escalation_seconds=1.0,
        recovery_seconds=5.0,
        recovery_step_seconds=1.0,
    )
    base.update(overrides)
    return LadderThresholds(**base)


def test_ladder_has_seven_ordered_steps():
    assert len(STEPS) == LEVEL_MAX + 1
    assert [step.level for step in STEPS] == list(range(LEVEL_MAX + 1))


def test_ladder_order_matches_planning_section_9():
    assert STEPS[1].shape.vlm_fruit is False
    assert STEPS[2].shape.sam_interval_multiplier == 2
    assert STEPS[3].shape.incident_periodic is False
    assert STEPS[4].shape.incident_frames == 4
    assert STEPS[5].shape.light_fps_scale == 0.5
    assert STEPS[6].shape.previews is False


def test_light_and_trigger_never_drop():
    for step in STEPS:
        assert step.shape.incident_trigger is True
        assert step.shape.light_fps_scale > 0
    with pytest.raises(LadderConfigError):
        WorkloadShape(incident_trigger=False).validate(level=1)
    with pytest.raises(LadderConfigError):
        WorkloadShape(light_fps_scale=0.0).validate(level=5)


def test_queue_trigger_escalates_one_step_at_a_time():
    engine = LadderEngine(fast())
    signals = {"queue_depth_ratio": 0.95}
    assert engine.observe(signals, now=0.0).level == 0  # inside sustain window
    assert engine.observe(signals, now=1.0).level == 1  # first sustained breach
    assert engine.observe(signals, now=1.5).level == 1  # escalation interval not elapsed
    assert engine.observe(signals, now=2.5).level == 2
    assert engine.observe(signals, now=3.5).level == 3


def test_light_p95_trigger_uses_sixty_second_sustain():
    engine = LadderEngine(fast(light_sustain_seconds=2.0))
    signals = {"light_p95_ms": 1800.0}
    assert engine.observe(signals, now=0.0).level == 0
    assert engine.observe(signals, now=1.0).level == 0
    assert engine.observe(signals, now=2.0).level == 1


def test_hot_gpu_walks_the_ladder_in_order():
    engine = LadderEngine(fast())
    signals = {"gpu_temperature_c": 90.0}
    levels = []
    for tick in range(0, 6):
        decision = engine.observe(signals, now=float(tick))
        if not levels or levels[-1] != decision.level:
            levels.append(decision.level)
    assert levels == [1, 2, 3, 4, 5, 6]
    assert engine.level == LEVEL_MAX
    assert STEPS[engine.level].shape.previews is False


def test_decode_error_reaches_fps_step_in_order():
    engine = LadderEngine(fast())
    signals = {"decode_error_ratio": 0.20}
    seen = []
    for tick in range(0, 10):
        decision = engine.observe(signals, now=float(tick))
        if not seen or seen[-1] != decision.level:
            seen.append(decision.level)
    assert seen == [1, 2, 3, 4, 5, 6]
    assert engine.level == 6
    assert STEPS[engine.level].shape.light_fps_scale == 0.5


def test_no_trigger_means_no_escalation():
    engine = LadderEngine(fast())
    decision = engine.observe({"queue_depth_ratio": 0.10}, now=0.0)
    assert decision.level == 0
    assert decision.triggers == ()


def test_hysteresis_blocks_immediate_recovery():
    engine = LadderEngine(fast(recovery_seconds=10.0))
    engine.observe({"queue_depth_ratio": 0.95}, now=0.0)
    engine.observe({"queue_depth_ratio": 0.95}, now=1.0)
    assert engine.level == 1
    assert engine.observe({}, now=10.5).level == 1  # clear window not reached
    assert engine.observe({}, now=11.0).level == 0  # one step down after the window


def test_recovery_walks_down_one_level_per_step():
    engine = LadderEngine(fast(recovery_seconds=1.0, recovery_step_seconds=1.0))
    signals = {"queue_depth_ratio": 0.95}
    for tick in range(0, 4):
        engine.observe(signals, now=float(tick))
    assert engine.level == 3
    assert engine.observe({}, now=5.0).level == 2
    assert engine.observe({}, now=6.0).level == 1
    assert engine.observe({}, now=7.0).level == 0
    assert engine.observe({}, now=8.0).level == 0


def test_reset_is_one_step_and_clears_triggers():
    engine = LadderEngine(fast())
    signals = {"queue_depth_ratio": 0.95}
    for tick in range(0, 4):
        engine.observe(signals, now=float(tick))
    assert engine.level >= 3
    decision = engine.reset(now=99.0)
    assert decision.level == 0
    assert decision.changed is True
    assert engine.history[-1]["reason"] == "operator_rollback"


def test_level_is_capped():
    engine = LadderEngine(fast(escalation_seconds=0.0))
    signals = {"decode_error_ratio": 0.99}
    for tick in range(0, 30):
        engine.observe(signals, now=float(tick))
    assert engine.level == LEVEL_MAX


def test_thresholds_load_from_environment_and_reject_bad_values():
    thresholds = LadderThresholds.from_environ(
        {
            "DEGRADATION_QUEUE_RATIO": "0.7",
            "DEGRADATION_GPU_TEMP_C": "80",
            "DEGRADATION_RECOVERY_SECONDS": "120",
        }
    )
    assert thresholds.queue_ratio == 0.7
    assert thresholds.gpu_temperature_c == 80.0
    assert thresholds.recovery_seconds == 120.0
    with pytest.raises(LadderConfigError):
        LadderThresholds.from_environ({"DEGRADATION_QUEUE_RATIO": "1.5"})
    with pytest.raises(LadderConfigError):
        LadderThresholds.from_environ({"DEGRADATION_QUEUE_RATIO": "abc"})
