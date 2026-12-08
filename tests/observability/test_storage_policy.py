"""Storage policy: fruit processed-only, human event-window-only, auditable."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.storage.policy import (
    HumanEvidenceRecorder,
    StorageCounters,
    StoragePolicy,
    StoragePolicyError,
    audit_tree,
    offer_skipped_frame,
    write_fruit_run,
)

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def policy(**overrides) -> StoragePolicy:
    values = {
        "human_event_types": ("unauthorized_entry", "crowding", "explicit_event"),
        "pre_event_seconds": 5.0,
        "post_event_seconds": 5.0,
        "max_event_frames": 3,
    }
    values.update(overrides)
    return StoragePolicy(**values)


def test_forbidden_storage_switches_cannot_be_enabled() -> None:
    with pytest.raises(StoragePolicyError):
        StoragePolicy(fruit_skipped_frames=True)
    with pytest.raises(StoragePolicyError):
        StoragePolicy(human_store_all_processed_frames=True)
    with pytest.raises(StoragePolicyError):
        StoragePolicy(human_event_types=())


def test_fruit_skipped_frames_are_never_written(tmp_path: Path) -> None:
    counters = StorageCounters()
    for _ in range(100):
        decision = offer_skipped_frame(
            tmp_path,
            camera_id="cam-1",
            run_id="run-1",
            stage="count",
            policy=policy(),
            counters=counters,
        )
        assert decision.store is False
        assert decision.reason == "skipped_frame"
    assert list(tmp_path.rglob("*")) == []
    assert counters.snapshot()["rejected_total"] == {"skipped_frame": 100}
    assert counters.snapshot()["all_frame_write_attempts_total"] == 100


def test_fruit_processed_frame_is_one_image_and_one_prediction(tmp_path: Path) -> None:
    counters = StorageCounters()
    directory = write_fruit_run(
        tmp_path,
        camera_id="cam-1",
        run_id="run-1",
        stage="count",
        image=b"png-bytes",
        prediction={"count": 42},
        policy=policy(),
        counters=counters,
    )
    assert directory is not None
    files = sorted(path.name for path in Path(directory).iterdir())
    assert files == ["count.json", "count.png"]
    assert counters.snapshot()["written_total"] == {"fruit_processed": 1}


def test_human_recorder_stores_only_the_evidence_window(tmp_path: Path) -> None:
    counters = StorageCounters()
    recorder = HumanEvidenceRecorder(tmp_path, policy(), counters=counters)
    directory = recorder.record(
        camera_id="cam-2",
        event_id="event-9",
        event_type="crowding",
        occurred_at_utc=NOW,
        frames=[
            (-6.0, b"before"),
            (-4.0, b"inside-pre"),
            (0.0, b"event"),
            (4.9, b"inside-post"),
            (7.0, b"after"),
            (1.0, b"over-cap"),
        ],
    )
    assert directory is not None
    files = sorted(path.name for path in Path(directory).iterdir())
    assert files == ["evidence.json", "frame_00.jpg", "frame_01.jpg", "frame_02.jpg"]
    rejected = counters.snapshot()["rejected_total"]
    assert rejected["before_evidence_window"] == 1
    assert rejected["after_evidence_window"] == 1
    assert rejected["frame_cap"] == 1


def test_human_recorder_ignores_unlisted_event_types(tmp_path: Path) -> None:
    recorder = HumanEvidenceRecorder(tmp_path, policy())
    assert (
        recorder.record(
            camera_id="cam-2",
            event_id="event-1",
            event_type="some_other_event",
            occurred_at_utc=NOW,
            frames=[(0.0, b"x")],
        )
        is None
    )
    assert recorder.counters.snapshot()["rejected_total"] == {
        "event_type_not_allowed": 1
    }


def test_real_fruit_store_writes_one_artifact_and_never_skipped(
    tmp_path: Path,
) -> None:
    from app.fruit.model import FruitStage, ProcessedArtifact
    from app.fruit.store import ProcessedFrameStore

    store = ProcessedFrameStore(str(tmp_path))
    store.save(
        ProcessedArtifact(
            run_id="run-1",
            stage=FruitStage.COUNT,
            image=b"png",
            prediction={"count": 12},
        )
    )
    for _ in range(50):
        store.note_skipped("run-2", FruitStage.COUNT, "not_processed")

    files = sorted(
        str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*") if path.is_file()
    )
    assert files == ["run-1/count.json", "run-1/count.png"]
    report = audit_tree(tmp_path)
    assert report.ok is True
    assert report.artifacts == 2


def test_audit_flags_a_per_frame_dump(tmp_path: Path) -> None:
    dump = tmp_path / "frames" / "frame_000001"
    dump.mkdir(parents=True)
    (dump / "frame_000001.jpg").write_bytes(b"jpeg")
    report = audit_tree(tmp_path)
    assert report.ok is False
    assert report.per_frame_files == 1
    assert any("per_frame" in item for item in report.violations)


def test_audit_accepts_the_policy_shaped_tree(tmp_path: Path) -> None:
    write_fruit_run(
        tmp_path,
        camera_id="cam-1",
        run_id="run-1",
        stage="quality",
        image=b"png",
        prediction={"grade": "A"},
        policy=policy(),
    )
    HumanEvidenceRecorder(tmp_path, policy()).record(
        camera_id="cam-2",
        event_id="event-1",
        event_type="unauthorized_entry",
        occurred_at_utc=NOW,
        frames=[(0.0, b"jpeg")],
    )
    report = audit_tree(tmp_path)
    assert report.ok is True
    assert report.artifacts == 4


def test_disk_error_does_not_escape_the_camera_loop(tmp_path: Path) -> None:
    def broken_encoder(frame: object) -> bytes:
        raise OSError("disk full")

    recorder = HumanEvidenceRecorder(tmp_path, policy(), encoder=broken_encoder)
    assert (
        recorder.record(
            camera_id="cam-2",
            event_id="event-1",
            event_type="crowding",
            occurred_at_utc=NOW,
            frames=[(0.0, object())],
        )
        is None
    )
    assert recorder.counters.snapshot()["write_errors_total"] == {
        "human_event_evidence": 1
    }
