"""Unit tests for the degradation actuator and its read surfaces."""

from __future__ import annotations

from dataclasses import dataclass

from app.degradation.ladder import LadderThresholds
from app.degradation.runtime import DegradationController, queue_ratio


@dataclass(frozen=True, slots=True)
class FakeSnapshot:
    queue: str
    depth: int
    max_depth: int


def fast(**overrides) -> LadderThresholds:
    base = dict(
        queue_sustain_seconds=0.0,
        light_sustain_seconds=0.0,
        escalation_seconds=0.0,
        recovery_seconds=0.0,
        recovery_step_seconds=0.0,
    )
    base.update(overrides)
    return LadderThresholds(**base)


def climb(controller: DegradationController, level: int, signals=None) -> None:
    signals = signals or {"queue_depth_ratio": 0.99}
    while controller.engine.level < level:
        controller.observe(signals)


def test_queue_ratio_uses_protected_queues_only():
    snapshots = [
        FakeSnapshot("q.rt.light", 8, 8),
        FakeSnapshot("q.vlm.incident", 2, 8),
        FakeSnapshot("q.vlm.fruit", 32, 32),
    ]
    assert queue_ratio(snapshots) == 1.0
    assert queue_ratio([FakeSnapshot("q.vlm.fruit", 32, 32)]) is None


def test_fruit_queue_pressure_does_not_degrade_light():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    snapshots = [
        FakeSnapshot("q.rt.light", 0, 8),
        FakeSnapshot("q.vlm.fruit", 32, 32),
    ]
    decision = controller.observe({"queue_depth_ratio": 1.0}, queue_snapshots=snapshots)
    assert decision.level == 0
    assert decision.triggers == ()


def test_controller_escalates_from_queue_snapshots():
    controller = DegradationController(thresholds=fast(), clock=lambda: 100.0)
    snapshots = [FakeSnapshot("q.rt.light", 8, 8)]
    decision = controller.observe({"queue_depth_ratio": None}, queue_snapshots=snapshots)
    assert decision.level == 1
    assert decision.step.name == "stop_fruit_vlm"


def test_light_stays_on_and_trigger_stays_on_at_every_level():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    climb(controller, 6)
    for level in range(0, 7):
        controller.engine.level = level
        pipelines = controller.pipelines()
        assert pipelines["light"] is True
        assert pipelines["incident_trigger"] is True


def test_ladder_reduces_fps_then_previews():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    climb(controller, 5)
    assert controller.light_fps(1.0) == 0.5
    assert controller.effective_interval_seconds(2.0) == 4.0
    assert controller.previews_enabled() is True
    climb(controller, 6)
    assert controller.previews_enabled() is False


def test_env_overrides_describe_the_effective_workload():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    climb(controller, 4)
    overrides = controller.env_overrides()
    assert overrides["DEGRADATION_LEVEL"] == "4"
    assert overrides["DEGRADATION_INCIDENT_FRAMES"] == "4"
    assert overrides["DEGRADATION_INCIDENT_PIXELS"] == "256"
    assert overrides["DEGRADATION_SAM_INTERVAL_MULTIPLIER"] == "2"
    assert overrides["DEGRADATION_SAM_REUSE_MASK"] == "true"


def test_status_is_serialisable_and_has_no_recursion():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    controller.observe({"vram_ratio": 0.95})
    status = controller.status()
    assert status["level"] == 1
    assert status["pipelines"]["vlm_fruit"] is False
    assert status["overrides"]["DEGRADATION_REASON"] == "vram_ratio"
    assert status["max_level"] == 6


def test_reset_is_one_action():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    climb(controller, 5)
    decision = controller.reset(reason="canary_abort")
    assert decision.level == 0
    assert controller.light_fps(1.0) == 1.0
    assert controller.previews_enabled() is True
    assert controller.status()["resets"] == 1


def test_disabled_controller_never_actuates():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0, enabled=False)
    decision = controller.observe({"queue_depth_ratio": 0.99})
    assert decision.level == 0
    assert decision.reason == "disabled"
    assert controller.env_overrides()["DEGRADATION_LEVEL"] == "0"


def test_metrics_render_bounded_trigger_labels():
    controller = DegradationController(thresholds=fast(), clock=lambda: 0.0)
    controller.observe({"queue_depth_ratio": 0.99, "vram_ratio": 0.95})
    text = controller.render_prometheus()
    assert "video_degradation_level 1" in text
    assert 'video_degradation_trigger{rule="queue_depth_ratio"} 1' in text
    assert 'video_degradation_trigger{rule="vram_ratio"} 1' in text
    assert 'video_degradation_trigger{rule="gpu_temperature_c"} 0' in text
    assert 'video_degradation_pipeline_enabled{pipeline="light"} 1' in text
    # Bounded label set: no camera id and no free-text reason in the exposition.
    assert "camera_id" not in text
