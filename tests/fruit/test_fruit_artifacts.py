"""Artifact policy: one processed image per run, skipped frames never stored."""

from __future__ import annotations

import json
import os

import pytest

from app.fruit.model import FruitStage
from app.fruit.store import ProcessedFrameStore
from app.fruit.testing import FakeSam, build_harness, make_profile


def test_skipped_frame_is_never_stored(harness) -> None:
    h = build_harness(
        harness.clock,
        harness.settings,
        sam=FakeSam(no_image_cameras={"cam-000"}),
    )
    h.source.add_profile(make_profile(0, quality_enabled=False), next_due_at=h.clock.now)
    h.sweep()
    h.drain()

    assert h.artifacts.count() == 0
    assert len(h.artifacts.skipped) >= 1
    assert all(item[2] == "no_processed_frame" for item in h.artifacts.skipped)
    run = h.source.runs()[0]
    assert h.stage_record(run.run_id, FruitStage.COUNT).status.value == "failed"
    assert h.metrics.skipped_frames >= 1
    assert h.metrics.artifacts_saved == 0


def test_run_stores_one_processed_image_and_two_predictions(harness) -> None:
    aligned = -(-int(harness.clock.now) // 1800) * 1800
    harness.clock.now = float(aligned)
    harness.source.add_profile(
        make_profile(0, count_minutes=5, quality_minutes=30),
        next_due_at=harness.clock.now,
    )
    harness.sweep()
    harness.drain()

    run = harness.source.runs()[0]
    count = harness.stage_record(run.run_id, FruitStage.COUNT)
    assert count is not None and count.prediction is not None
    quality = harness.stage_record(run.run_id, FruitStage.QUALITY)
    assert quality is not None and quality.prediction is not None
    assert len(harness.artifacts.refs(run.run_id)) == 1
    assert harness.artifacts.count() == 1


def test_processed_frame_store_writes_one_image_and_prediction(tmp_path) -> None:
    store = ProcessedFrameStore(str(tmp_path))
    from app.fruit.model import ProcessedArtifact

    ref = store.save(
        ProcessedArtifact(
            run_id="run-1",
            stage=FruitStage.COUNT,
            image=b"\xff\xd8image",
            prediction={"fruit_count": 7},
        )
    )
    assert os.path.isfile(ref)
    with open(ref, "rb") as handle:
        assert handle.read() == b"\xff\xd8image"
    with open(os.path.join(tmp_path, "run-1", "count.json"), encoding="utf-8") as handle:
        assert json.load(handle) == {"fruit_count": 7}
    assert store.refs("run-1") == [ref]

    # A skipped frame produces no file at all.
    store.note_skipped("run-1", FruitStage.QUALITY, "no_processed_frame")
    assert store.refs("run-1") == [ref]


def test_empty_image_is_rejected(tmp_path) -> None:
    from app.fruit.model import ProcessedArtifact

    store = ProcessedFrameStore(str(tmp_path))
    with pytest.raises(ValueError, match="artifact_rejected"):
        store.save(
            ProcessedArtifact(
                run_id="run-2",
                stage=FruitStage.COUNT,
                image=b"",
                prediction={"fruit_count": 0},
            )
        )
