"""HTTP surface for the degradation ladder."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.degradation.api import create_degradation_router
from app.degradation.ladder import LadderThresholds
from app.degradation.runtime import DegradationController


def build(enabled: bool = True) -> tuple[TestClient, DegradationController]:
    controller = DegradationController(
        thresholds=LadderThresholds(
            queue_sustain_seconds=0.0,
            escalation_seconds=0.0,
            recovery_seconds=0.0,
            recovery_step_seconds=0.0,
        ),
        clock=lambda: 0.0,
        enabled=enabled,
    )
    app = FastAPI()
    app.include_router(create_degradation_router(controller_provider=lambda: controller))
    return TestClient(app), controller


def test_status_reports_level_and_pipelines():
    client, controller = build()
    controller.observe({"queue_depth_ratio": 0.99})
    response = client.get("/api/v1/degradation/status")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["level"] == 1
    assert data["pipelines"]["light"] is True
    assert data["pipelines"]["incident_trigger"] is True


def test_reset_requires_write_key_when_configured(monkeypatch):
    client, controller = build()
    controller.observe({"queue_depth_ratio": 0.99})
    monkeypatch.setenv("OBSERVABILITY_WRITE_KEY", "secret")
    assert client.post("/api/v1/degradation/reset").status_code == 401
    response = client.post(
        "/api/v1/degradation/reset",
        headers={"X-Observability-Key": "secret"},
    )
    assert response.status_code == 200
    assert response.json()["data"]["level"] == 0


def test_reset_is_one_step(monkeypatch):
    monkeypatch.delenv("OBSERVABILITY_WRITE_KEY", raising=False)
    client, controller = build()
    for _ in range(8):
        controller.observe({"vram_ratio": 0.97})
    assert controller.engine.level == 6
    response = client.post(
        "/api/v1/degradation/reset",
        headers={"X-Degradation-Reason": "canary_abort"},
    )
    assert response.status_code == 200
    assert response.json()["data"]["level"] == 0
    assert controller.status()["history"][-1]["reason"] == "canary_abort"


@pytest.mark.parametrize("enabled", [True, False])
def test_status_is_available_in_both_modes(enabled):
    client, _ = build(enabled=enabled)
    response = client.get("/api/v1/degradation/status")
    assert response.status_code == 200
    assert response.json()["data"]["enabled"] is enabled
