"""ROI has one canonical contract: normalized frame space, one geometry type."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.contracts import (
    ROI_FULL_FRAME,
    RoiSpec,
    full_frame_roi,
    roi_from_camera_region,
    roi_from_pallet_corners,
)


FIXTURES = Path(__file__).parent / "fixtures"
CORNERS = [
    {"x": 0.12, "y": 0.34},
    {"x": 0.68, "y": 0.32},
    {"x": 0.71, "y": 0.83},
    {"x": 0.15, "y": 0.85},
]


def roi_fixture() -> dict:
    return json.loads((FIXTURES / "roi_spec.json").read_text(encoding="utf-8"))


def test_valid_roi_uses_normalized_frame_space() -> None:
    roi = RoiSpec.model_validate(roi_fixture())
    assert roi.kind == "pallet"
    assert roi.coordinate_space == "normalized_frame"
    assert len(roi.points) == 4


@pytest.mark.parametrize("kind", ["pallet", "queue", "restricted"])
def test_all_non_full_kinds_share_one_geometry_contract(kind: str) -> None:
    data = {**roi_fixture(), "kind": kind}
    roi = RoiSpec.model_validate(data)
    assert roi.coordinate_space == "normalized_frame"


def test_pixel_coordinates_are_rejected() -> None:
    data = roi_fixture()
    data["points"][0] = {"x": 640.0, "y": 360.0}
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        RoiSpec.model_validate(data)


def test_unknown_coordinate_space_is_rejected() -> None:
    data = {**roi_fixture(), "coordinate_space": "pixels"}
    with pytest.raises(ValidationError, match="coordinate_space"):
        RoiSpec.model_validate(data)


def test_unknown_roi_kind_is_rejected() -> None:
    data = {**roi_fixture(), "kind": "zone"}
    with pytest.raises(ValidationError, match="kind"):
        RoiSpec.model_validate(data)


def test_full_frame_carries_no_points() -> None:
    data = {**roi_fixture(), "kind": "full_frame", "points": []}
    roi = RoiSpec.model_validate(data)
    assert roi.points == ()
    assert roi.roi_id != ROI_FULL_FRAME or roi.kind == "full_frame"
    with pytest.raises(ValidationError, match="roi_full_frame_invalid"):
        RoiSpec.model_validate({**roi_fixture(), "kind": "full_frame"})


def test_full_frame_helper_is_explicit() -> None:
    roi = full_frame_roi(camera_id="camera-001")
    assert roi.roi_id == ROI_FULL_FRAME
    assert roi.kind == "full_frame"


def test_exclusion_polygon_bounds_are_enforced() -> None:
    data = {**roi_fixture(), "exclusion_polygons": [[{"x": 0.1, "y": 0.1}, {"x": 2.0, "y": 0.2}, {"x": 0.3, "y": 0.3}]]}
    with pytest.raises(ValidationError):
        RoiSpec.model_validate(data)


def test_legacy_sources_convert_to_identical_geometry() -> None:
    """CameraRegion and FruitCameraProfile produce one and the same RoiSpec."""

    from_region = roi_from_camera_region(
        roi_id="roi:pallet:camera-001",
        camera_id="camera-001",
        main_polygon=CORNERS,
        kind="pallet",
        geometry_version=2,
    )
    from_profile = roi_from_pallet_corners(
        camera_id="camera-001",
        corners=CORNERS,
        roi_id="roi:pallet:camera-001",
        geometry_version=2,
    )
    assert from_region.points == from_profile.points
    assert from_region.exclusion_polygons == from_profile.exclusion_polygons
    assert from_region.coordinate_space == from_profile.coordinate_space
    assert from_region.kind == from_profile.kind == "pallet"
    assert from_region.roi_id == from_profile.roi_id
    assert from_region.geometry_version == from_profile.geometry_version == 2
    assert from_region.source == "camera_region"
    assert from_profile.source == "fruit_profile"


def test_pallet_adapter_rejects_pixel_corners() -> None:
    with pytest.raises(ValidationError):
        roi_from_pallet_corners(
            camera_id="camera-001",
            corners=[{"x": 100, "y": 200}, {"x": 300, "y": 200}, {"x": 300, "y": 400}, {"x": 100, "y": 400}],
        )


def test_pallet_adapter_requires_four_corners() -> None:
    with pytest.raises(ValueError, match="roi_pallet_invalid"):
        roi_from_pallet_corners(camera_id="camera-001", corners=CORNERS[:3])


def test_camera_region_adapter_accepts_point_pairs() -> None:
    roi = roi_from_camera_region(
        roi_id="roi:queue:camera-001",
        camera_id="camera-001",
        main_polygon=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)],
        kind="queue",
    )
    assert len(roi.points) == 3
    assert roi.source == "camera_region"
