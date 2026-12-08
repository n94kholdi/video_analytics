"""Bounded admission: batch, concurrency, queue depth, TTL, reservation."""

from __future__ import annotations

import time

import pytest

from app.inference.admission import AdmissionRejected, ModelGate, Ticket
from app.inference.config import load_inference_config


def ticket(priority: int, *, deadline_ms: int = 10_000, reserved: int = 0, task: str = "t") -> Ticket:
    now = time.monotonic()
    return Ticket(
        ticket_id=f"{task}-{priority}-{now}",
        task=task,
        priority=priority,
        enqueued_at=now,
        deadline_at=now + deadline_ms / 1000.0,
        reserved_slots=reserved,
    )


def test_batch_size_and_concurrency_are_capped():
    gate = ModelGate("m", max_concurrency=2, max_queue_depth=64, batch_size=3)
    gate.submit(ticket(0))
    gate.submit(ticket(0))
    gate.submit(ticket(0))
    gate.submit(ticket(0))
    first = gate.next_batch(timeout=0.01)
    assert len(first) == 2  # capacity, not batch size, binds here
    gate.complete(len(first))
    second = gate.next_batch(timeout=0.01)
    assert len(second) == 2
    gate.complete(len(second))
    assert gate.stats()["max_batch_seen"] <= 3


def test_queue_full_is_rejected_with_reason():
    gate = ModelGate("m", max_concurrency=1, max_queue_depth=2, batch_size=1)
    gate.submit(ticket(10))
    gate.submit(ticket(10))
    with pytest.raises(AdmissionRejected) as exc:
        gate.submit(ticket(10))
    assert exc.value.reason == "queue_full"
    assert gate.stats()["rejected_queue_full"] == 1


def test_expired_work_is_dropped_not_run():
    gate = ModelGate("m", max_concurrency=1, max_queue_depth=4, batch_size=1)
    gate.submit(ticket(50, deadline_ms=1))
    time.sleep(0.02)
    assert gate.next_batch(timeout=0.01) == []
    assert gate.stats()["expired_in_queue"] == 1


def test_expired_at_intake_is_rejected():
    gate = ModelGate("m", max_concurrency=1, max_queue_depth=4, batch_size=1)
    with pytest.raises(AdmissionRejected) as exc:
        gate.submit(ticket(50, deadline_ms=-1))
    assert exc.value.reason == "expired"


def test_incident_runs_before_fruit_and_keeps_reserved_token():
    gate = ModelGate("vlm", max_concurrency=2, max_queue_depth=32, batch_size=1)
    gate.submit(ticket(50, task="fruit", reserved=1))
    gate.submit(ticket(50, task="fruit", reserved=1))
    gate.submit(ticket(10, task="incident"))
    first = gate.next_batch(timeout=0.01)
    assert [item.task for item in first] == ["incident"]
    # One token is reserved for incident, so only one fruit job may use the rest.
    second = gate.next_batch(timeout=0.01)
    assert [item.task for item in second] == ["fruit"]
    assert gate.next_batch(timeout=0.01) == []
    gate.complete(2)
    assert [item.task for item in gate.next_batch(timeout=0.01)] == ["fruit"]


def test_old_fruit_ages_past_a_fresh_incident():
    clock = {"now": 1000.0}
    gate = ModelGate("vlm", max_concurrency=1, max_queue_depth=8, batch_size=1, clock=lambda: clock["now"])
    old = Ticket("old", "fruit", 50, enqueued_at=0.0, deadline_at=10_000.0)
    gate.submit(old)
    clock["now"] = 200.0
    gate.submit(ticket(10, task="incident"))
    picked = gate.next_batch(timeout=0.01)
    assert [item.ticket_id for item in picked] == ["old"]


def test_profile_gate_keeps_incident_priority_under_fruit_load():
    config = load_inference_config({"INFERENCE_GPU_IDS": "0,1", "INFERENCE_ROLE": "vlm"})
    from app.inference.admission import GateSet

    gates = GateSet(dict(config.models), clock=time.monotonic)
    gate = gates.gate("vlm_incident")
    fruit = config.models["vlm_fruit"]
    for _ in range(8):
        gate.submit(ticket(50, task="vlm_fruit", reserved=fruit.reserved_slots))
    gate.submit(ticket(10, task="vlm_incident"))
    assert gate.next_batch(timeout=0.01)[0].task == "vlm_incident"
    gates.close()
