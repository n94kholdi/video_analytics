"""Gateway surface: liveness, readiness, jobs, metrics, crash behaviour."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.inference.codec import encode_frames
from app.inference.serve import create_app
from app.inference.testing import fake_frames, inference_config


def wait_for(predicate, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(scope="module")
def client(monkeypatch_module=None):
    import os

    os.environ["INFERENCE_ADAPTER"] = "fake"
    app = create_app(inference_config(INFERENCE_ROLE="vlm"))
    with TestClient(app) as test_client:
        yield test_client


def test_readyz_reports_warm_resident_model(client: TestClient):
    response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["ready"] is True


def test_healthz_is_independent_of_model_readiness(client: TestClient):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_infer_accepts_frames_for_both_lanes(client: TestClient):
    frames = encode_frames(fake_frames(2))
    incident = client.post(
        "/v1/infer",
        json={"task": "vlm_incident", "op": "interpret", "payload": {"frames": frames}},
    )
    fruit = client.post(
        "/v1/infer",
        json={"task": "vlm_fruit", "op": "interpret_fruit_quality", "payload": {"frames": frames}},
    )
    assert incident.status_code == 200, incident.text
    assert fruit.status_code == 200, fruit.text
    assert incident.json()["data"]["task"] == "vlm"


def test_status_and_metrics_expose_gpu_map_and_gates(client: TestClient):
    status = client.get("/status").json()["data"]
    assert status["config"]["models"]["vlm_incident"]["gpus"] == [1]
    assert status["gates"]["vlm"]["max_concurrency"] == 2
    assert status["unload_after_job"] is False
    metrics = client.get("/metrics").text
    assert "inference_admitted_total" in metrics
    assert "inference_queue_depth" in metrics


def test_unknown_task_is_a_clean_error(client: TestClient):
    response = client.post("/v1/infer", json={"task": "nope", "op": "interpret", "payload": {}})
    assert response.status_code == 422


def test_child_crash_keeps_gateway_live_and_readiness_honest(client: TestClient):
    supervisor = client.app.state.inference.executor.supervisor
    supervisor.kill("vlm")
    assert wait_for(lambda: not supervisor.children["vlm"].alive(), timeout=5.0)
    assert client.get("/healthz").status_code == 200
    refused = client.post(
        "/v1/infer",
        json={"task": "vlm_incident", "op": "interpret", "payload": {}},
    )
    assert refused.status_code in {503, 504}
    assert wait_for(lambda: client.get("/readyz").json()["ready"], timeout=30.0)
    recovered = client.post(
        "/v1/infer",
        json={"task": "vlm_incident", "op": "interpret", "payload": {}},
    )
    assert recovered.status_code == 200, recovered.text
