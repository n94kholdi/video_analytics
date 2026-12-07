"""Contract tests: every schema accepts a valid fixture and rejects bad ones."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.contracts import (
    ArtifactRef,
    FrameEnvelope,
    InferenceRequest,
    InferenceResult,
    MessageMeta,
    ModelDescriptor,
    QueueEnvelope,
    RoiSpec,
    TriggerEvent,
)


FIXTURES = Path(__file__).parent / "fixtures"

SCHEMA_CASES = {
    "frame_envelope": FrameEnvelope,
    "roi_spec": RoiSpec,
    "inference_request": InferenceRequest,
    "inference_result": InferenceResult,
    "trigger_event": TriggerEvent,
    "artifact_ref": ArtifactRef,
    "queue_envelope": QueueEnvelope,
    "model_descriptor": ModelDescriptor,
}

MESSAGE_SCHEMAS = {
    "frame_envelope": FrameEnvelope,
    "inference_request": InferenceRequest,
    "inference_result": InferenceResult,
    "trigger_event": TriggerEvent,
    "queue_envelope": QueueEnvelope,
}

MANDATORY_META = (
    "schema_version",
    "message_id",
    "trace_id",
    "camera_id",
    "site_id",
    "captured_at_utc",
    "monotonic_ts",
    "ttl_ms",
    "priority",
    "roi_id",
)

ALL_MODELS = (
    MessageMeta,
    ArtifactRef,
    ModelDescriptor,
    RoiSpec,
    FrameEnvelope,
    InferenceRequest,
    InferenceResult,
    TriggerEvent,
    QueueEnvelope,
)


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SCHEMA_CASES))
def test_valid_fixture_is_accepted(name: str) -> None:
    model = SCHEMA_CASES[name]
    parsed = model.model_validate(fixture(name))
    assert isinstance(parsed, model)


@pytest.mark.parametrize("name", sorted(SCHEMA_CASES))
def test_fixture_round_trips(name: str) -> None:
    model = SCHEMA_CASES[name]
    parsed = model.model_validate(fixture(name))
    again = model.model_validate(parsed.model_dump(mode="json"))
    assert again == parsed


@pytest.mark.parametrize("name", sorted(MESSAGE_SCHEMAS))
@pytest.mark.parametrize("field", MANDATORY_META)
def test_missing_mandatory_metadata_is_rejected(name: str, field: str) -> None:
    model = MESSAGE_SCHEMAS[name]
    data = copy.deepcopy(fixture(name))
    del data["meta"][field]
    with pytest.raises(ValidationError):
        model.model_validate(data)


@pytest.mark.parametrize("name", sorted(MESSAGE_SCHEMAS))
def test_unknown_major_version_is_rejected(name: str) -> None:
    model = MESSAGE_SCHEMAS[name]
    data = copy.deepcopy(fixture(name))
    data["meta"]["schema_version"] = "2.0"
    with pytest.raises(ValidationError, match="schema_version_unsupported"):
        model.model_validate(data)


@pytest.mark.parametrize(
    ("name", "mutation", "match"),
    [
        ("frame_envelope", lambda d: d["meta"].update(schema_version="1"), "schema_version_invalid"),
        ("frame_envelope", lambda d: d["meta"].update(message_id="not-a-uuid"), "message_id_invalid"),
        ("frame_envelope", lambda d: d["meta"].update(captured_at_utc="2026-12-07T10:00:00"), "timestamp_not_utc"),
        ("frame_envelope", lambda d: d["meta"].update(ttl_ms=0), "greater than 0"),
        ("frame_envelope", lambda d: d["meta"].update(priority=15), "priority"),
        ("frame_envelope", lambda d: d.update(pixel_format="raw-bytes"), "pixel_format"),
        ("frame_envelope", lambda d: d.update(frame_uri="data:image/jpeg;base64,AAAA"), "frame_uri_invalid"),
        ("inference_request", lambda d: d.update(max_new_tokens=None), "vlm_token_cap_missing"),
        ("inference_request", lambda d: d.update(task="light"), "model_task_mismatch"),
        ("inference_request", lambda d: d["meta"].update(roi_id="roi:other"), "roi_id_mismatch"),
        ("inference_result", lambda d: d.update(status="ok", error_code="E1"), "result_error_code_forbidden"),
        ("inference_result", lambda d: d.update(status="timeout", error_code=None), "result_error_code_missing"),
        ("trigger_event", lambda d: d.update(cooldown_sec=-1), "greater than or equal to 0"),
        ("artifact_ref", lambda d: d.update(sha256="zz"), "artifact_sha256_invalid"),
        ("artifact_ref", lambda d: d.update(uri="relative/path.jpg"), "artifact_uri_invalid"),
        ("model_descriptor", lambda d: d.update(task="tracking"), "task"),
        ("queue_envelope", lambda d: d["payload"]["meta"].update(message_id="99999999-9999-4999-8999-999999999999"), "queue_meta_mismatch"),
        ("queue_envelope", lambda d: d.update(drop_policy="dlq", max_attempts=0), "queue_retry_missing"),
        ("queue_envelope", lambda d: d.update(payload_kind="trigger_event"), "payload_kind_mismatch"),
    ],
)
def test_invalid_mutation_is_rejected(name: str, mutation, match: str) -> None:
    model = SCHEMA_CASES[name]
    data = fixture(name)
    mutation(data)
    with pytest.raises(ValidationError, match=match):
        model.model_validate(data)


@pytest.mark.parametrize("name", sorted(SCHEMA_CASES))
def test_extra_fields_are_rejected(name: str) -> None:
    model = SCHEMA_CASES[name]
    data = fixture(name)
    data["unexpected_field"] = "x"
    with pytest.raises(ValidationError, match="Extra inputs"):
        model.model_validate(data)


@pytest.mark.parametrize("name", sorted(SCHEMA_CASES))
def test_no_raw_dict_field(name: str) -> None:
    """No contract field is an untyped dict; nested models are typed."""

    model = SCHEMA_CASES[name]
    for field in model.model_fields.values():
        annotation = str(field.annotation)
        assert "dict" not in annotation, f"{name}.{field} leaks a raw dict"
        assert "Any" not in annotation, f"{name}.{field} leaks Any"


def test_measurement_replaces_free_form_payload() -> None:
    result = InferenceResult.model_validate(fixture("inference_result"))
    assert result.measurements[0].key == "people_count"
    assert result.measurements[0].value == 12.0
