"""Policy table tests: every queue is bounded and matches PLANNING section 6."""

from __future__ import annotations

import pytest

from app.contracts.base import Priority
from app.contracts.schemas import QueueName
from app.queue.specs import QUEUE_NAMES, QueueSpec, default_specs

EXPECTED = {
    "q.rt.light": (int(Priority.LIGHT), 400, "oldest", 0),
    "q.sam.fruit": (int(Priority.SAM_FRUIT), 600_000, "oldest", 1),
    "q.vlm.incident": (int(Priority.INCIDENT), 60_000, "expired", 1),
    "q.vlm.fruit": (int(Priority.FRUIT), 900_000, "oldest", 1),
    "q.postprocess": (int(Priority.POSTPROCESS), 300_000, "dlq", 3),
}


def test_all_five_queues_are_declared() -> None:
    assert set(QUEUE_NAMES) == set(EXPECTED)


@pytest.mark.parametrize("name", QUEUE_NAMES)
def test_every_queue_is_bounded(name: QueueName) -> None:
    spec = default_specs(environ={})[name]
    assert spec.max_depth > 0
    assert spec.ttl_ms > 0
    assert spec.drop_policy in {"oldest", "expired", "dlq"}
    assert spec.max_attempts >= 0
    assert spec.max_depth <= 1024


@pytest.mark.parametrize("name", QUEUE_NAMES)
def test_policy_matches_planning(name: QueueName) -> None:
    spec = default_specs(environ={})[name]
    priority, ttl_ms, drop_policy, max_attempts = EXPECTED[name]
    assert spec.priority == priority
    assert spec.ttl_ms == ttl_ms
    assert spec.drop_policy == drop_policy
    assert spec.max_attempts == max_attempts


def test_light_depth_is_two_times_light_workers() -> None:
    assert default_specs(environ={}, light_workers=6)["q.rt.light"].max_depth == 12


def test_env_override_changes_depth_and_ttl() -> None:
    specs = default_specs(
        environ={
            "QUEUE_MAX_DEPTH_Q_VLM_FRUIT": "7",
            "QUEUE_TTL_MS_Q_VLM_FRUIT": "1000",
        }
    )
    assert specs["q.vlm.fruit"].max_depth == 7
    assert specs["q.vlm.fruit"].ttl_ms == 1000


def test_unbounded_or_invalid_spec_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_depth"):
        QueueSpec(
            name="q.postprocess",
            priority=20,
            max_depth=0,
            ttl_ms=1000,
            drop_policy="dlq",
            max_attempts=1,
        )
    with pytest.raises(ValueError, match="requires max_attempts"):
        QueueSpec(
            name="q.postprocess",
            priority=20,
            max_depth=10,
            ttl_ms=1000,
            drop_policy="dlq",
            max_attempts=0,
        )
