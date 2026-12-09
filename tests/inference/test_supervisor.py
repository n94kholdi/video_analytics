"""Process isolation: one worker crash must not stop another role (S6)."""

from __future__ import annotations

import time

import pytest

from app.inference.supervisor import WorkerSupervisor
from app.inference.testing import inference_config


def wait_for(predicate, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(scope="module")
def supervisor():
    config = inference_config(INFERENCE_ROLE="all")
    sup = WorkerSupervisor(config, adapter_kind="fake", auto_restart=True)
    results = sup.start(timeout=40.0)
    assert results, "no role process started"
    yield sup
    sup.stop()


def test_every_role_process_is_ready(supervisor: WorkerSupervisor):
    status = supervisor.status()
    assert set(status) == {"light", "sam", "vlm"}
    for role, state in status.items():
        assert state["alive"] is True, role
        assert state["ready"] is True, role


def test_jobs_route_to_the_owning_process(supervisor: WorkerSupervisor):
    assert supervisor.execute("vlm_incident", "interpret", {"frames": [1]})["task"] == "vlm"
    assert supervisor.execute("light", "detect", {})["task"] == "yolo"
    assert supervisor.execute("sam_fruit", "mask", {})["task"] == "sam"


def test_killing_one_worker_does_not_kill_the_others(supervisor: WorkerSupervisor):
    supervisor.kill("vlm")
    assert wait_for(lambda: not supervisor.children["vlm"].alive(), timeout=5.0)
    # The other two roles are untouched.
    assert supervisor.live("light") is True
    assert supervisor.live("sam") is True
    assert supervisor.execute("light", "detect", {})["task"] == "yolo"
    assert supervisor.execute("sam_fruit", "mask", {})["task"] == "sam"
    # And the crashed role restarts on its own.
    assert wait_for(lambda: supervisor.ready("vlm"), timeout=30.0)
    assert supervisor.execute("vlm_incident", "interpret", {})["task"] == "vlm"
    assert supervisor.status()["vlm"]["restarts"] >= 1


def test_hard_crash_inside_a_job_is_reported_and_isolated(supervisor: WorkerSupervisor):
    with pytest.raises(Exception):
        supervisor.execute("vlm_incident", "crash_process", {})
    assert wait_for(lambda: supervisor.ready("light"), timeout=10.0)
    assert wait_for(lambda: supervisor.ready("vlm"), timeout=30.0)


def test_sequential_release_worker_serves_jobs_while_cold():
    config = inference_config(
        INFERENCE_ROLE="vlm", INFERENCE_RELEASE_POLICY="sequential_release"
    )
    sup = WorkerSupervisor(config, adapter_kind="fake", auto_restart=False)
    try:
        assert sup.start(timeout=40.0)["vlm"] is True
        # Cold, but ready: the worker can load the model per job.
        assert sup.ready("vlm") is True
        for _ in range(3):
            assert sup.execute("vlm_incident", "interpret", {"frames": [1]})["task"] == "vlm"
        assert sup.ready("vlm") is True
    finally:
        sup.stop()
