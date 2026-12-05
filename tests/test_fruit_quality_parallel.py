from __future__ import annotations

import numpy as np

from app.insights.service import VideoInsightService, merge_fruit_quality_with_counting


def _quality_result() -> dict[str, object]:
    return {
        "has_fruit": True,
        "label": "تازه",
        "freshness_score": 80,
        "distribution": {"fresh": 80, "middle": 15, "rotten": 5},
        "fruit_count_estimate": 2,
        "confidence": 90,
        "summary_fa": "بار سالم است.",
        "quality_mode": "estimated",
        "image_width": 100,
        "image_height": 100,
        "per_fruit_quality": [],
    }


def _counting_result() -> dict[str, object]:
    return {
        "job_id": "count-job",
        "frames": [
            {
                "pallet_polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "image_width": 100,
                "image_height": 100,
                "fruits": [
                    {
                        "fruit_id": 1,
                        "box": [10, 10, 30, 30],
                        "inside_pallet": True,
                        "size": {"width_mm": 40.0, "length_mm": 42.0, "equivalent_diameter_mm": 41.0, "area_mm2": 1200.0},
                    },
                    {
                        "fruit_id": 2,
                        "box": [40, 40, 60, 60],
                        "inside_pallet": True,
                        "size": {"width_mm": 38.0, "length_mm": 39.0, "equivalent_diameter_mm": 38.5, "area_mm2": 1100.0},
                    },
                ],
            }
        ],
    }


def test_merge_attaches_region_quality_to_each_counted_fruit() -> None:
    merged = merge_fruit_quality_with_counting(_quality_result(), _counting_result())

    assert merged["counted_fruits_total"] == 2
    assert merged["evaluated_fruits_count"] == 2
    assert merged["fruit_count_estimate"] == 2
    assert merged["counting_job_id"] == "count-job"
    assert merged["pallet_polygon"] == [[0, 0], [100, 0], [100, 100], [0, 100]]
    records = merged["per_fruit_quality"]
    assert [record["fruit_id"] for record in records] == [1, 2]
    assert records[0]["size"]["width_mm"] == 40.0
    assert merged["freshness_score_mean"] == 80.0


def test_merge_honours_roi_filter_for_fruit_outside_pallet() -> None:
    counting = _counting_result()
    counting["frames"][0]["fruits"].append({
        "fruit_id": 3,
        "box": [110, 110, 130, 130],
        "inside_pallet": False,
        "size": None,
    })

    merged = merge_fruit_quality_with_counting(
        _quality_result(),
        counting,
        filter_outside_roi=True,
    )

    assert merged["counted_fruits_total"] == 3
    assert merged["evaluated_fruits_count"] == 2
    assert [record["fruit_id"] for record in merged["per_fruit_quality"]] == [1, 2]


def test_roi_quality_bypasses_counting_and_uses_selected_crop(monkeypatch) -> None:
    service = VideoInsightService()
    calls: list[list[list[float]]] = []

    def fake_roi(frames, *, roi_polygon):
        calls.append(roi_polygon)
        return {"quality_mode": "estimated", "per_fruit_quality": []}

    monkeypatch.setattr(service, "_interpret_fruit_quality_with_roi", fake_roi)

    result = service.interpret_fruit_quality(
        [np.zeros((20, 20, 3), dtype=np.uint8)],
        roi_polygon=[[0, 0], [10, 0], [10, 10]],
    )

    assert result == {"quality_mode": "estimated", "per_fruit_quality": []}
    assert calls == [[[0, 0], [10, 0], [10, 10]]]
