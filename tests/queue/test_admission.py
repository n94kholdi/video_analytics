"""Admission contract: an envelope must match its queue policy."""

from __future__ import annotations

import pytest

from app.queue.testing import make_envelope


def test_envelope_from_another_queue_is_rejected(broker_factory, clock) -> None:
    broker = broker_factory()
    fruit = make_envelope("q.vlm.fruit", clock=clock)
    wrong = fruit.model_copy(update={"queue": "q.vlm.incident"})
    with pytest.raises(ValueError, match="queue_priority_mismatch"):
        broker.enqueue(wrong)


def test_envelope_drop_policy_must_match(broker_factory, clock) -> None:
    broker = broker_factory()
    envelope = make_envelope("q.postprocess", clock=clock)
    wrong = envelope.model_copy(update={"drop_policy": "oldest"})
    with pytest.raises(ValueError, match="queue_drop_policy_mismatch"):
        broker.enqueue(wrong)


def test_envelope_retry_budget_must_match(broker_factory, clock) -> None:
    broker = broker_factory()
    envelope = make_envelope("q.postprocess", clock=clock)
    wrong = envelope.model_copy(update={"max_attempts": 1})
    with pytest.raises(ValueError, match="queue_max_attempts_mismatch"):
        broker.enqueue(wrong)
