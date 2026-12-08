"""SLO hysteresis, firing, resolution, and scrape shape."""

from __future__ import annotations

from app.observability.prometheus import parse, scalar, validate
from app.observability.slo import AlertEvaluator, SloRule, default_rules


def test_alert_fires_only_after_the_for_window(clock) -> None:
    evaluator = AlertEvaluator(clock=clock)
    values = {
        "light_p95_ms": 2000.0,
        "queue_depth_ratio": 0.1,
        "vram_ratio": 0.1,
        "drop_ratio": 0.0,
    }
    assert evaluator.evaluate(values)[0]["firing"] is False
    clock.advance(59.0)
    assert evaluator.evaluate(values)[0]["firing"] is False
    clock.advance(1.0)
    states = evaluator.evaluate(values)
    assert states[0]["firing"] is True
    assert states[0]["severity"] == "warning"
    assert states[0]["value"] == 2000.0
    assert states[0]["runbook"].endswith("#light-p95-latency")


def test_alert_resolves_and_records_the_time(clock) -> None:
    evaluator = AlertEvaluator(clock=clock)
    values = {"queue_depth_ratio": 0.95}
    for _ in range(2):
        evaluator.evaluate(values)
        clock.advance(30.0)
    firing = [state for state in evaluator.states() if state["firing"]]
    assert [state["rule"] for state in firing] == ["queue_depth_high"]
    evaluator.evaluate({"queue_depth_ratio": 0.2})
    resolved = next(
        state for state in evaluator.states() if state["rule"] == "queue_depth_high"
    )
    assert resolved["firing"] is False
    assert resolved["resolved_at"] is not None
    assert evaluator.summary()["firing"] == []


def test_missing_input_is_not_a_breach(clock) -> None:
    evaluator = AlertEvaluator(clock=clock)
    states = evaluator.evaluate({})
    assert all(state["firing"] is False for state in states)
    assert all(state["value"] is None for state in states)


def test_critical_severity_and_custom_rule(clock) -> None:
    rule = SloRule(
        "custom_vram",
        "vram_ratio",
        "gt",
        0.9,
        "critical",
        0,
        "VRAM high",
        "vram-high",
    )
    evaluator = AlertEvaluator((rule,), clock=clock)
    states = evaluator.evaluate({"vram_ratio": 0.95})
    assert states[0]["firing"] is True
    assert evaluator.summary()["critical"] == ["custom_vram"]


def test_default_rules_are_config_driven(monkeypatch) -> None:
    monkeypatch.setenv("SLO_LIGHT_P95_MS", "900")
    rules = {rule.name: rule for rule in default_rules()}
    assert rules["light_p95_latency"].threshold == 900.0


def test_scrape_has_every_rule_and_parses(clock) -> None:
    evaluator = AlertEvaluator(clock=clock)
    evaluator.evaluate({"drop_ratio": 0.5})
    samples = parse(evaluator.render_prometheus())
    assert validate(samples) == []
    assert scalar(samples, "video_slo_alert", rule="drop_ratio") == 0.0
    assert scalar(samples, "video_slo_threshold", rule="light_p95_latency") == 1500.0
    assert scalar(samples, "video_slo_value", rule="drop_ratio") == 0.5
