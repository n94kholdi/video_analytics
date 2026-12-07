"""Boundary schemas for frames, inference, triggers and queue routing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, field_validator, model_validator

from app.contracts.base import ArtifactRef, ContractModel, MessageMeta, ModelDescriptor
from app.contracts.roi import RoiSpec


InferenceTask = Literal["light", "sam_fruit", "vlm_incident", "vlm_fruit"]
QueueName = Literal[
    "q.rt.light", "q.sam.fruit", "q.vlm.incident", "q.vlm.fruit", "q.postprocess"
]
DropPolicy = Literal["oldest", "expired", "dlq"]
ResultStatus = Literal["ok", "error", "timeout", "rejected"]


class DetectionRecord(ContractModel):
    """One detection in frame pixel coordinates of the source frame."""

    frame_index: int = Field(ge=0)
    xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(default=0, ge=0)
    class_name: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def box_is_ordered(self) -> "DetectionRecord":
        x1, y1, x2, y2 = self.xyxy
        if x2 < x1 or y2 < y1:
            raise ValueError("detection_xyxy_invalid: coordinates must be ordered")
        return self


class Measurement(ContractModel):
    """Typed numeric measurement. Replaces ad-hoc ``dict[str, object]``."""

    key: str = Field(min_length=1, max_length=64)
    value: float
    unit: str = Field(default="count", min_length=1, max_length=16)


class FrameEnvelope(ContractModel):
    """One sampled frame. Pixels stay in the ring buffer, never in the message."""

    meta: MessageMeta
    frame_index: int = Field(ge=0)
    width: int = Field(gt=0, le=8192)
    height: int = Field(gt=0, le=8192)
    pixel_format: Literal["bgr24", "rgb24", "nv12", "jpeg"]
    frame_age_ms: float = Field(ge=0, le=60_000)
    frame_uri: str | None = Field(default=None, max_length=2048)

    @field_validator("frame_uri")
    @classmethod
    def frame_uri_is_reference(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "://" not in value and not value.startswith("/"):
            raise ValueError("frame_uri_invalid: frame bytes must not be inlined")
        return value


class _InferenceBase(ContractModel):
    meta: MessageMeta
    task: InferenceTask
    model: ModelDescriptor
    roi: RoiSpec

    @model_validator(mode="after")
    def roi_matches_meta(self) -> "_InferenceBase":
        if self.roi.roi_id != self.meta.roi_id:
            raise ValueError("roi_id_mismatch: roi.roi_id must equal meta.roi_id")
        if self.roi.camera_id != self.meta.camera_id:
            raise ValueError("roi_camera_mismatch: roi camera must equal meta camera")
        if self.model.task != self.task:
            raise ValueError("model_task_mismatch: model.task must equal task")
        return self


class InferenceRequest(_InferenceBase):
    frames: tuple[FrameEnvelope, ...] = Field(min_length=1, max_length=16)
    deadline_ms: int = Field(gt=0, le=600_000)
    idempotency_key: str = Field(min_length=1, max_length=128)
    batch_size: int = Field(default=1, ge=1, le=64)
    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    pixel_budget: int | None = Field(default=None, ge=64, le=4096)
    prompt_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def frames_match_camera(self) -> "InferenceRequest":
        for frame in self.frames:
            if frame.meta.camera_id != self.meta.camera_id:
                raise ValueError("frame_camera_mismatch: every frame must match camera_id")
        if self.task in {"vlm_incident", "vlm_fruit"} and self.max_new_tokens is None:
            raise ValueError("vlm_token_cap_missing: VLM requests need max_new_tokens")
        return self


class InferenceResult(_InferenceBase):
    request_message_id: str = Field(min_length=1, max_length=64)
    status: ResultStatus
    detections: tuple[DetectionRecord, ...] = Field(default=(), max_length=1024)
    measurements: tuple[Measurement, ...] = Field(default=(), max_length=128)
    mask_refs: tuple[ArtifactRef, ...] = Field(default=(), max_length=64)
    latency_ms: float = Field(ge=0, le=3_600_000)
    error_code: str | None = Field(default=None, max_length=64)
    error_detail: str | None = Field(default=None, max_length=1000)

    @field_validator("request_message_id")
    @classmethod
    def request_id_is_uuid(cls, value: str) -> str:
        from uuid import UUID

        try:
            UUID(value)
        except ValueError as exc:
            raise ValueError("request_message_id_invalid: expected UUID") from exc
        return value

    @model_validator(mode="after")
    def result_status_contract(self) -> "InferenceResult":
        if self.status == "ok" and self.error_code is not None:
            raise ValueError("result_error_code_forbidden: ok result carries no error_code")
        if self.status != "ok" and self.error_code is None:
            raise ValueError("result_error_code_missing: non-ok result needs error_code")
        return self


class TriggerEvent(ContractModel):
    """A domain rule fired. Rule identity and cooldown are part of the contract."""

    meta: MessageMeta
    event_type: Literal[
        "unauthorized_entry",
        "crowding",
        "queue_threshold",
        "explicit_event",
        "fruit_ready",
    ]
    rule_id: str = Field(min_length=1, max_length=128)
    rule_version: str = Field(min_length=1, max_length=64)
    dedup_key: str = Field(min_length=1, max_length=256)
    cooldown_sec: int = Field(ge=0, le=86_400)
    measurements: tuple[Measurement, ...] = Field(default=(), max_length=128)
    evidence: tuple[ArtifactRef, ...] = Field(default=(), max_length=32)
    model: ModelDescriptor | None = None


_PAYLOAD_TYPES: dict[str, type[ContractModel]] = {
    "frame": FrameEnvelope,
    "inference_request": InferenceRequest,
    "inference_result": InferenceResult,
    "trigger_event": TriggerEvent,
}


class QueueEnvelope(ContractModel):
    """Routing envelope for a bounded queue.

    The routing ``meta`` mirrors the payload ``meta``; equality is enforced so a
    drop or retry cannot change the identity of the carried message.
    """

    meta: MessageMeta
    queue: QueueName
    payload_kind: Literal["frame", "inference_request", "inference_result", "trigger_event"]
    payload: FrameEnvelope | InferenceRequest | InferenceResult | TriggerEvent
    enqueued_at_utc: datetime
    attempt: int = Field(default=0, ge=0, le=10)
    max_attempts: int = Field(default=0, ge=0, le=10)
    dedupe_key: str | None = Field(default=None, max_length=256)
    drop_policy: DropPolicy

    @field_validator("enqueued_at_utc")
    @classmethod
    def enqueued_is_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp_not_utc: timezone is required")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def payload_matches_routing(self) -> "QueueEnvelope":
        expected = _PAYLOAD_TYPES[self.payload_kind]
        if not isinstance(self.payload, expected):
            raise ValueError(
                f"payload_kind_mismatch: expected {expected.__name__}"
            )
        payload_meta = self.payload.meta
        for field in ("message_id", "trace_id", "camera_id", "priority", "ttl_ms"):
            if getattr(payload_meta, field) != getattr(self.meta, field):
                raise ValueError(f"queue_meta_mismatch: {field} differs from payload")
        if self.drop_policy == "dlq" and self.max_attempts == 0:
            raise ValueError("queue_retry_missing: dlq requires max_attempts > 0")
        return self
