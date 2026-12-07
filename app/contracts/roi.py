"""One canonical ROI contract for pallet, queue and restricted areas.

Geometry has exactly one representation: normalized points in [0,1] relative
to the camera frame. The legacy ``CameraRegion.mainPolygon`` and
``FruitCameraProfile.corners`` shapes are converted here and only here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import Field, field_validator, model_validator

from app.contracts.base import ContractModel, ROI_FULL_FRAME


RoiKind = Literal["pallet", "queue", "restricted", "full_frame"]


class RoiPoint(ContractModel):
    """Normalized frame coordinate. Pixel coordinates are rejected."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class RoiSpec(ContractModel):
    """Canonical ROI. One kind, one coordinate space, one geometry version."""

    roi_id: str = Field(min_length=1, max_length=128)
    camera_id: str = Field(min_length=1, max_length=128)
    kind: RoiKind
    coordinate_space: Literal["normalized_frame"] = "normalized_frame"
    points: tuple[RoiPoint, ...] = ()
    exclusion_polygons: tuple[tuple[RoiPoint, ...], ...] = ()
    geometry_version: int = Field(default=1, ge=1)
    source: Literal["camera_region", "fruit_profile", "config"] = "config"

    @field_validator("points")
    @classmethod
    def polygon_has_three_points(cls, value: tuple[RoiPoint, ...]) -> tuple[RoiPoint, ...]:
        if value and len(value) < 3:
            raise ValueError("roi_polygon_invalid: polygon needs at least 3 points")
        return value

    @field_validator("exclusion_polygons")
    @classmethod
    def exclusions_are_polygons(
        cls, value: tuple[tuple[RoiPoint, ...], ...]
    ) -> tuple[tuple[RoiPoint, ...], ...]:
        for polygon in value:
            if len(polygon) < 3:
                raise ValueError(
                    "roi_exclusion_invalid: exclusion polygon needs at least 3 points"
                )
        return value

    @model_validator(mode="after")
    def kind_requires_geometry(self) -> "RoiSpec":
        if self.kind == "full_frame" and self.points:
            raise ValueError("roi_full_frame_invalid: full_frame must not carry points")
        if self.kind != "full_frame" and not self.points:
            raise ValueError("roi_geometry_missing: kind requires a polygon")
        return self


def _to_point(value: object) -> RoiPoint:
    """Accept legacy ``{x, y}`` dicts or ``(x, y)`` pairs."""

    if isinstance(value, Mapping):
        if "x" not in value or "y" not in value:
            raise ValueError("roi_point_invalid: mapping needs x and y")
        return RoiPoint(x=float(value["x"]), y=float(value["y"]))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError("roi_point_invalid: pair must have 2 values")
        return RoiPoint(x=float(value[0]), y=float(value[1]))
    raise ValueError("roi_point_invalid: expected mapping or pair")


def _to_polygon(values: object) -> tuple[RoiPoint, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError("roi_polygon_invalid: expected a sequence of points")
    return tuple(_to_point(item) for item in values)


def roi_from_camera_region(
    *,
    roi_id: str,
    camera_id: str,
    main_polygon: object,
    exclusion_polygons: object = (),
    kind: RoiKind = "restricted",
    geometry_version: int = 1,
) -> RoiSpec:
    """Adapt a ``CameraRegion`` row (normalized JSON polygons)."""

    exclusions_raw = exclusion_polygons or ()
    if not isinstance(exclusions_raw, Sequence) or isinstance(exclusions_raw, (str, bytes)):
        raise ValueError("roi_exclusion_invalid: expected a sequence of polygons")
    return RoiSpec(
        roi_id=roi_id,
        camera_id=camera_id,
        kind=kind,
        points=_to_polygon(main_polygon),
        exclusion_polygons=tuple(_to_polygon(item) for item in exclusions_raw),
        geometry_version=geometry_version,
        source="camera_region",
    )


def roi_from_pallet_corners(
    *,
    camera_id: str,
    corners: object,
    roi_id: str | None = None,
    geometry_version: int = 1,
) -> RoiSpec:
    """Adapt the legacy four-point ``FruitCameraProfile.corners`` pallet ROI."""

    points = _to_polygon(corners)
    if len(points) != 4:
        raise ValueError("roi_pallet_invalid: expected exactly 4 corners")
    return RoiSpec(
        roi_id=roi_id or f"roi:pallet:{camera_id}",
        camera_id=camera_id,
        kind="pallet",
        points=points,
        geometry_version=geometry_version,
        source="fruit_profile",
    )


def full_frame_roi(*, camera_id: str, roi_id: str = ROI_FULL_FRAME) -> RoiSpec:
    """Explicit whole-frame ROI. Use it instead of a missing ``roi_id``."""

    return RoiSpec(
        roi_id=roi_id,
        camera_id=camera_id,
        kind="full_frame",
        source="config",
    )
