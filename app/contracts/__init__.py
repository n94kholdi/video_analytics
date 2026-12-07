"""Versioned cross-boundary contracts for the analytics platform.

Import from this package only; internal module layout is an implementation
detail. Nothing in the running application imports it yet (S1 is additive).
"""

from app.contracts.base import (
    ROI_FULL_FRAME,
    SCHEMA_VERSION,
    SUPPORTED_MAJOR,
    ArtifactRef,
    ContractModel,
    MessageMeta,
    ModelDescriptor,
    Priority,
)
from app.contracts.roi import (
    RoiKind,
    RoiPoint,
    RoiSpec,
    full_frame_roi,
    roi_from_camera_region,
    roi_from_pallet_corners,
)
from app.contracts.schemas import (
    DetectionRecord,
    FrameEnvelope,
    InferenceRequest,
    InferenceResult,
    Measurement,
    QueueEnvelope,
    TriggerEvent,
)

__all__ = [
    "ROI_FULL_FRAME",
    "SCHEMA_VERSION",
    "SUPPORTED_MAJOR",
    "ArtifactRef",
    "ContractModel",
    "DetectionRecord",
    "FrameEnvelope",
    "InferenceRequest",
    "InferenceResult",
    "Measurement",
    "MessageMeta",
    "ModelDescriptor",
    "Priority",
    "QueueEnvelope",
    "RoiKind",
    "RoiPoint",
    "RoiSpec",
    "TriggerEvent",
    "full_frame_roi",
    "roi_from_camera_region",
    "roi_from_pallet_corners",
]
