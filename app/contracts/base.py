"""Versioned message primitives shared by every service boundary.

These models are additive: no existing pipeline stage imports them yet. They
define the wire contract for S2+ so that a producer and a consumer cannot
exchange a raw dictionary.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import IntEnum
import re
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


SCHEMA_VERSION = "1.0"
SUPPORTED_MAJOR = 1
ROI_FULL_FRAME = "roi:full-frame"

_SCHEMA_VERSION_RE = re.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MEDIA_TYPE_RE = re.compile(r"^[a-z]+/[a-z0-9.+-]+$")
_URI_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|/)\S*$")


class Priority(IntEnum):
    """Queue priorities from PLANNING section 6. Lower number runs first."""

    LIGHT = 0
    INCIDENT = 10
    POSTPROCESS = 20
    SAM_FRUIT = 30
    FRUIT = 50


class ContractModel(BaseModel):
    """Strict base for every cross-boundary model."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp_not_utc: timezone is required")
    return value.astimezone(timezone.utc)


class MessageMeta(ContractModel):
    """Mandatory metadata. No boundary message is valid without all of it."""

    schema_version: str = Field(min_length=1, max_length=16)
    message_id: str = Field(min_length=1, max_length=64)
    trace_id: str = Field(min_length=1, max_length=128)
    camera_id: str = Field(min_length=1, max_length=128)
    site_id: str = Field(min_length=1, max_length=128)
    captured_at_utc: datetime
    monotonic_ts: float = Field(ge=0)
    ttl_ms: int = Field(gt=0, le=86_400_000)
    priority: Priority
    roi_id: str = Field(min_length=1, max_length=128)

    @field_validator("schema_version")
    @classmethod
    def supported_major(cls, value: str) -> str:
        match = _SCHEMA_VERSION_RE.fullmatch(value)
        if match is None:
            raise ValueError("schema_version_invalid: expected '<major>.<minor>'")
        if int(match.group("major")) != SUPPORTED_MAJOR:
            raise ValueError(
                f"schema_version_unsupported: major {match.group('major')} is not supported"
            )
        return value

    @field_validator("message_id")
    @classmethod
    def message_id_is_uuid(cls, value: str) -> str:
        try:
            UUID(value)
        except ValueError as exc:
            raise ValueError("message_id_invalid: expected UUID") from exc
        return value

    @field_validator("captured_at_utc")
    @classmethod
    def captured_at_is_utc(cls, value: datetime) -> datetime:
        return _require_utc(value)


class ArtifactRef(ContractModel):
    """Reference to a stored artifact. Pixels and blobs never travel inline."""

    artifact_id: str = Field(min_length=1, max_length=128)
    uri: str = Field(min_length=1, max_length=2048)
    media_type: str
    bytes: int = Field(ge=0)
    sha256: str
    retention_class: Literal[
        "ephemeral", "fruit_processed", "human_event", "event_db"
    ]
    created_at_utc: datetime
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)

    @field_validator("uri")
    @classmethod
    def uri_has_scheme_or_root(cls, value: str) -> str:
        if _URI_RE.fullmatch(value) is None:
            raise ValueError("artifact_uri_invalid: expected scheme:// or absolute path")
        return value

    @field_validator("media_type")
    @classmethod
    def media_type_is_strict(cls, value: str) -> str:
        if _MEDIA_TYPE_RE.fullmatch(value) is None:
            raise ValueError("artifact_media_type_invalid: expected type/subtype")
        return value

    @field_validator("sha256")
    @classmethod
    def sha256_is_hex(cls, value: str) -> str:
        if _SHA256_RE.fullmatch(value) is None:
            raise ValueError("artifact_sha256_invalid: expected 64 lowercase hex chars")
        return value

    @field_validator("created_at_utc")
    @classmethod
    def created_at_is_utc(cls, value: datetime) -> datetime:
        return _require_utc(value)


class ModelDescriptor(ContractModel):
    """Model identity travels with every result. Result without it is invalid."""

    model_id: str = Field(min_length=1, max_length=256)
    model_version: str = Field(min_length=1, max_length=128)
    task: Literal["light", "sam_fruit", "vlm_incident", "vlm_fruit"]
    runtime: Literal["onnxruntime", "transformers", "vllm", "tensorrt", "opencv"]
    precision: Literal["fp32", "fp16", "bf16", "int8"]
    gpu_ids: tuple[int, ...] = ()
    resident: bool = True
    input_shape: tuple[int, ...] | None = None

    @field_validator("gpu_ids")
    @classmethod
    def gpu_ids_are_non_negative(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(gpu_id < 0 for gpu_id in value):
            raise ValueError("model_gpu_ids_invalid: gpu ids must be >= 0")
        return value
