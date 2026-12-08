"""Artifact storage policy enforcement (PLANNING section 10.1).

Two rules only, and both are tested:

* Fruit stores the processed image and its prediction. A skipped frame is never
  written, and there is no configuration that turns skipped-frame storage on.
* Human analytics stores the evidence window of a named event. It never stores
  every processed frame, and it never opens a new RTSP session to do it.

The existing fruit writer already writes one artifact per run and stage; this
module adds the shared gate, the human evidence recorder, and an audit that reads
a directory tree and reports a per-frame dump as a violation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from threading import Lock
from typing import Callable, Iterable, Mapping, Sequence

DEFAULT_HUMAN_EVENTS = ("unauthorized_entry", "crowding", "explicit_event")
FRUIT_STAGES = ("count", "quality")


class StoragePolicyError(ValueError):
    """A configuration asks for storage the policy forbids."""


def _flag(value: object, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _positive(value: object, default: float) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of one storage question."""

    store: bool
    artifact: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class StoragePolicy:
    """Config-driven policy. The two forbidden switches cannot be enabled."""

    fruit_store_processed_image: bool = True
    fruit_store_prediction: bool = True
    fruit_skipped_frames: bool = False
    human_store_event_frames: bool = True
    human_store_all_processed_frames: bool = False
    human_event_types: tuple[str, ...] = DEFAULT_HUMAN_EVENTS
    pre_event_seconds: float = 5.0
    post_event_seconds: float = 5.0
    max_event_frames: int = 10
    fruit_retention_days: int = 30
    human_event_retention_days: int = 30
    db_event_retention_days: int = 180

    def __post_init__(self) -> None:
        if self.fruit_skipped_frames:
            raise StoragePolicyError(
                "store_skipped_frames is forbidden: a skipped frame has no processed image"
            )
        if self.human_store_all_processed_frames:
            raise StoragePolicyError(
                "store_all_processed_frames is forbidden: human stores event evidence only"
            )
        if not self.human_event_types:
            raise StoragePolicyError("human_event_types must not be empty")
        if self.pre_event_seconds < 0 or self.post_event_seconds < 0:
            raise StoragePolicyError("event window bounds must not be negative")
        if self.max_event_frames < 1:
            raise StoragePolicyError("max_event_frames must be >= 1")
        if min(self.fruit_retention_days, self.human_event_retention_days) < 1:
            raise StoragePolicyError("retention days must be >= 1")

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> "StoragePolicy":
        env = os.environ if environ is None else environ
        raw_events = env.get("HUMAN_EVENT_TYPES")
        events = (
            tuple(item.strip() for item in raw_events.split(",") if item.strip())
            if raw_events
            else DEFAULT_HUMAN_EVENTS
        )
        return cls(
            fruit_store_processed_image=_flag(
                env.get("FRUIT_STORE_PROCESSED_IMAGE"), True
            ),
            fruit_store_prediction=_flag(env.get("FRUIT_STORE_PREDICTION"), True),
            fruit_skipped_frames=_flag(env.get("FRUIT_STORE_SKIPPED_FRAMES"), False),
            human_store_event_frames=_flag(env.get("HUMAN_STORE_EVENT_FRAMES"), True),
            human_store_all_processed_frames=_flag(
                env.get("HUMAN_STORE_ALL_PROCESSED_FRAMES"), False
            ),
            human_event_types=events,
            pre_event_seconds=_positive(env.get("HUMAN_PRE_EVENT_SECONDS"), 5.0),
            post_event_seconds=_positive(env.get("HUMAN_POST_EVENT_SECONDS"), 5.0),
            max_event_frames=int(_positive(env.get("HUMAN_MAX_EVENT_FRAMES"), 10)),
            fruit_retention_days=int(_positive(env.get("FRUIT_RETENTION_DAYS"), 30)),
            human_event_retention_days=int(
                _positive(env.get("HUMAN_EVENT_RETENTION_DAYS"), 30)
            ),
            db_event_retention_days=int(_positive(env.get("DB_EVENT_RETENTION_DAYS"), 180)),
        )

    # -- decisions -------------------------------------------------------
    def fruit_decision(self, *, processed: bool, has_prediction: bool) -> Decision:
        if not processed:
            return Decision(False, None, "skipped_frame")
        if not self.fruit_store_processed_image:
            return Decision(False, None, "processed_image_disabled")
        if self.fruit_store_prediction and not has_prediction:
            return Decision(False, None, "prediction_required")
        return Decision(True, "fruit_processed", "processed_frame")

    def human_decision(self, *, event_type: str, offset_seconds: float) -> Decision:
        if not self.human_store_event_frames:
            return Decision(False, None, "event_storage_disabled")
        if event_type not in self.human_event_types:
            return Decision(False, None, "event_type_not_allowed")
        if offset_seconds < -self.pre_event_seconds:
            return Decision(False, None, "before_evidence_window")
        if offset_seconds > self.post_event_seconds:
            return Decision(False, None, "after_evidence_window")
        return Decision(True, "human_event_evidence", "event_window")


@dataclass
class StorageCounters:
    """Counter set rendered on the metrics endpoint."""

    written: dict[str, int] = field(default_factory=dict)
    rejected: dict[str, int] = field(default_factory=dict)
    bytes_written: dict[str, int] = field(default_factory=dict)
    write_errors: dict[str, int] = field(default_factory=dict)
    all_frame_attempts: int = 0
    _lock: Lock = field(default_factory=Lock)

    def record_write(self, kind: str, size: int) -> None:
        with self._lock:
            self.written[kind] = self.written.get(kind, 0) + 1
            self.bytes_written[kind] = self.bytes_written.get(kind, 0) + size

    def record_reject(self, reason: str) -> None:
        with self._lock:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            if reason in {"skipped_frame", "all_processed_frame"}:
                self.all_frame_attempts += 1

    def record_error(self, kind: str) -> None:
        with self._lock:
            self.write_errors[kind] = self.write_errors.get(kind, 0) + 1

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "written_total": dict(self.written),
                "rejected_total": dict(self.rejected),
                "bytes_written_total": dict(self.bytes_written),
                "write_errors_total": dict(self.write_errors),
                "all_frame_write_attempts_total": self.all_frame_attempts,
            }

    def summary(self) -> dict[str, object]:
        return self.snapshot()

    def render_prometheus(self) -> str:
        data = self.snapshot()
        lines = [
            "# HELP video_storage_frames_written_total Artifacts written, by kind.",
            "# TYPE video_storage_frames_written_total counter",
        ]
        for kind, count in sorted(data["written_total"].items()):
            lines.append(f'video_storage_frames_written_total{{kind="{kind}"}} {count}')
        lines.append(
            "# HELP video_storage_frames_rejected_total Write requests refused by policy."
        )
        lines.append("# TYPE video_storage_frames_rejected_total counter")
        for reason, count in sorted(data["rejected_total"].items()):
            lines.append(
                f'video_storage_frames_rejected_total{{reason="{reason}"}} {count}'
            )
        lines.append("# TYPE video_storage_bytes_written_total counter")
        for kind, count in sorted(data["bytes_written_total"].items()):
            lines.append(f'video_storage_bytes_written_total{{kind="{kind}"}} {count}')
        lines.append("# TYPE video_storage_write_errors_total counter")
        for kind, count in sorted(data["write_errors_total"].items()):
            lines.append(f'video_storage_write_errors_total{{kind="{kind}"}} {count}')
        lines.append(
            "# HELP video_storage_all_frame_write_attempts_total Skipped or "
            "all-processed write requests. Must stay 0."
        )
        lines.append("# TYPE video_storage_all_frame_write_attempts_total counter")
        lines.append(
            f"video_storage_all_frame_write_attempts_total "
            f"{data['all_frame_write_attempts_total']}"
        )
        return "\n".join(lines) + "\n"


def _default_encoder(frame: object) -> bytes:
    """Frame bytes must be encoded by the caller. Kept explicit, not implicit."""

    if isinstance(frame, (bytes, bytearray)):
        return bytes(frame)
    raise TypeError("frame must be encoded bytes; pass an encoder for raw arrays")


class HumanEvidenceRecorder:
    """Write only the frames inside an event evidence window."""

    def __init__(
        self,
        root: str | Path,
        policy: StoragePolicy,
        *,
        counters: StorageCounters | None = None,
        encoder: Callable[[object], bytes] = _default_encoder,
    ) -> None:
        self.root = Path(root)
        self.policy = policy
        self.counters = counters or StorageCounters()
        self._encoder = encoder
        self._lock = Lock()

    def record(
        self,
        *,
        camera_id: str,
        event_id: str,
        event_type: str,
        occurred_at_utc: datetime,
        frames: Sequence[tuple[float, object]],
        context: Mapping[str, object] | None = None,
    ) -> str | None:
        """Persist at most ``max_event_frames`` frames from the window.

        ``frames`` is ``(offset_seconds_from_event, encoded_frame)`` in capture
        order. Frames outside the window are refused and counted, never written.
        A disk error is counted and returns ``None`` so a camera loop survives.
        """

        if occurred_at_utc.tzinfo is None:
            raise ValueError("occurred_at_utc must be timezone-aware")
        accepted: list[dict[str, object]] = []
        payloads: list[tuple[int, bytes]] = []
        for offset, frame in frames:
            decision = self.policy.human_decision(
                event_type=event_type, offset_seconds=float(offset)
            )
            if not decision.store:
                self.counters.record_reject(decision.reason)
                continue
            if len(payloads) >= self.policy.max_event_frames:
                self.counters.record_reject("frame_cap")
                continue
            try:
                data = self._encoder(frame)
            except (TypeError, ValueError, OSError):
                self.counters.record_error("human_event_evidence")
                continue
            payloads.append((len(payloads), data))
            accepted.append(
                {
                    "index": len(payloads) - 1,
                    "offset_seconds": round(float(offset), 3),
                }
            )
        if not payloads:
            return None
        directory = self.root / "human" / _safe(camera_id) / _safe(event_id)
        try:
            with self._lock:
                directory.mkdir(parents=True, exist_ok=True)
                for index, data in payloads:
                    path = directory / f"frame_{index:02d}.jpg"
                    path.write_bytes(data)
                    self.counters.record_write("human_event_evidence", len(data))
                manifest = {
                    "event_id": event_id,
                    "event_type": event_type,
                    "camera_id": camera_id,
                    "occurred_at_utc": occurred_at_utc.astimezone(timezone.utc).isoformat(),
                    "pre_event_seconds": self.policy.pre_event_seconds,
                    "post_event_seconds": self.policy.post_event_seconds,
                    "frames": accepted,
                    "retention_days": self.policy.human_event_retention_days,
                    "context": dict(context or {}),
                }
                (directory / "evidence.json").write_text(
                    json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
                )
        except OSError:
            self.counters.record_error("human_event_evidence")
            return None
        return str(directory)


def _safe(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return cleaned[:96] or "unknown"


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Result of reading an artifact tree against the policy."""

    root: str
    artifacts: int
    violations: tuple[str, ...]
    per_frame_files: int

    @property
    def ok(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, object]:
        return {
            "root": self.root,
            "ok": self.ok,
            "artifacts": self.artifacts,
            "per_frame_files": self.per_frame_files,
            "violations": list(self.violations),
        }


_FORBIDDEN_DIRS = frozenset({"frames", "all_frames", "processed_frames"})
_FORBIDDEN_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm"})


def audit_tree(root: str | Path) -> AuditReport:
    """Report per-frame dumps and non-artifact media under ``root``.

    Allowed shapes:
      fruit/<camera>/<run>/<stage>.png|.json
      human/<camera>/<event>/frame_NN.jpg|evidence.json
      <run>/<stage>.png|.json   (existing ProcessedFrameStore layout)
    Any ``frames/`` tree, ``frame_*`` file outside a human event directory, or
    raw video is a violation.
    """

    base = Path(root)
    artifacts = 0
    per_frame = 0
    violations: list[str] = []
    if not base.exists():
        return AuditReport(str(base), 0, (), 0)
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        parts = path.relative_to(base).parts
        if any(part in _FORBIDDEN_DIRS for part in parts[:-1]):
            violations.append(f"per_frame_directory: {path.relative_to(base)}")
            per_frame += 1
            continue
        if path.suffix.lower() in _FORBIDDEN_SUFFIXES:
            violations.append(f"raw_video_artifact: {path.relative_to(base)}")
            continue
        family = parts[0]
        if family not in {"fruit", "human"}:
            if (
                len(parts) == 2
                and path.suffix.lower() in {".png", ".json"}
                and path.stem in FRUIT_STAGES
            ):
                artifacts += 1
                continue
            violations.append(f"unexpected_artifact_family: {path.relative_to(base)}")
            continue
        if len(parts) < 3:
            violations.append(f"unexpected_artifact_path: {path.relative_to(base)}")
            continue
        name = path.name
        if family == "fruit":
            if path.suffix.lower() not in {".png", ".json"}:
                violations.append(f"unexpected_fruit_artifact: {path.relative_to(base)}")
                continue
            if name.startswith("frame_"):
                violations.append(f"per_frame_artifact: {path.relative_to(base)}")
                per_frame += 1
                continue
            artifacts += 1
        elif family == "human":
            if name == "evidence.json":
                artifacts += 1
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                violations.append(f"unexpected_human_artifact: {path.relative_to(base)}")
                continue
            if not name.startswith("frame_"):
                violations.append(f"unexpected_human_artifact: {path.relative_to(base)}")
                continue
            artifacts += 1
        else:
            violations.append(f"unexpected_artifact_family: {path.relative_to(base)}")
    return AuditReport(str(base), artifacts, tuple(violations), per_frame)


def summarize_tree(root: str | Path) -> dict[str, object]:
    return audit_tree(root).to_dict()


def write_fruit_run(
    root: str | Path,
    *,
    camera_id: str,
    run_id: str,
    stage: str,
    image: bytes,
    prediction: Mapping[str, object] | None,
    policy: StoragePolicy,
    counters: StorageCounters | None = None,
) -> str | None:
    """Guarded fruit write: one processed image plus prediction per run and stage."""

    if stage not in FRUIT_STAGES:
        raise ValueError(f"unknown fruit stage {stage!r}")
    counter = counters or StorageCounters()
    decision = policy.fruit_decision(processed=True, has_prediction=prediction is not None)
    if not decision.store:
        counter.record_reject(decision.reason)
        return None
    if not image:
        counter.record_reject("empty_processed_image")
        return None
    directory = Path(root) / "fruit" / _safe(camera_id) / _safe(run_id)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{stage}.png").write_bytes(image)
        counter.record_write("fruit_processed", len(image))
        if policy.fruit_store_prediction and prediction is not None:
            (directory / f"{stage}.json").write_text(
                json.dumps(dict(prediction), ensure_ascii=False), encoding="utf-8"
            )
    except OSError:
        counter.record_error("fruit_processed")
        return None
    return str(directory)


def offer_skipped_frame(
    root: str | Path,
    *,
    camera_id: str,
    run_id: str,
    stage: str,
    policy: StoragePolicy,
    counters: StorageCounters | None = None,
) -> Decision:
    """Explicit no-op for a skipped frame, with a counter. Never writes."""

    counter = counters or StorageCounters()
    decision = policy.fruit_decision(processed=False, has_prediction=False)
    if decision.store:  # pragma: no cover - policy forbids this at construction
        raise StoragePolicyError("policy allowed a skipped frame")
    counter.record_reject(decision.reason)
    return decision


def iter_artifact_files(root: str | Path) -> Iterable[Path]:
    base = Path(root)
    if not base.exists():
        return ()
    return (path for path in base.rglob("*") if path.is_file())
