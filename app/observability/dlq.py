"""Durable dead-letter queue with inspection and idempotent replay.

The broker keeps a bounded in-memory DLQ per queue (S2). That is enough to see a
drop while the process lives and not enough to debug one after a restart. This
module drains broker DLQ entries into an append-only JSONL file, exposes them for
inspection, and replays a record through a caller-supplied sink exactly once.

Contract: the DLQ record is an audit artifact, not a queue. It is capped by both
record count and bytes; the oldest record is evicted first and that eviction is
counted. Replay never mutates the original envelope.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from app.observability.registry import MetricsRegistry
from app.queue.broker import DlqEntry

DEFAULT_MAX_RECORDS = 10_000
DEFAULT_MAX_BYTES = 16 * 1024 * 1024


class DlqReplayError(RuntimeError):
    """The record cannot be replayed (invalid envelope or replay sink failed)."""


@dataclass(frozen=True, slots=True)
class DlqRecord:
    """One durable dead-letter record. ``envelope`` is the original JSON payload."""

    record_id: str
    queue: str
    reason: str
    attempts: int
    failed_at_utc: datetime
    message_id: str
    trace_id: str
    camera_id: str
    envelope: Mapping[str, Any]
    captured_at_utc: datetime
    replayed_at_utc: datetime | None = None
    replay_count: int = 0
    replay_result: str | None = None

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("failed_at_utc", "captured_at_utc", "replayed_at_utc"):
            value = payload[key]
            payload[key] = value.astimezone(timezone.utc).isoformat() if value else None
        payload["envelope"] = dict(self.envelope)
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "DlqRecord":
        return cls(
            record_id=str(payload["record_id"]),
            queue=str(payload["queue"]),
            reason=str(payload["reason"]),
            attempts=int(payload.get("attempts", 0)),
            failed_at_utc=_parse_utc(payload["failed_at_utc"]),
            message_id=str(payload.get("message_id", "")),
            trace_id=str(payload.get("trace_id", "")),
            camera_id=str(payload.get("camera_id", "")),
            envelope=dict(payload.get("envelope") or {}),
            captured_at_utc=_parse_utc(payload["captured_at_utc"]),
            replayed_at_utc=(
                _parse_utc(payload["replayed_at_utc"])
                if payload.get("replayed_at_utc")
                else None
            ),
            replay_count=int(payload.get("replay_count", 0)),
            replay_result=payload.get("replay_result"),
        )


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("DLQ timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def record_id_for(queue: str, message_id: str, attempts: int, failed_at_utc: str) -> str:
    """Deterministic id: capturing the same broker entry twice is a no-op."""

    digest = hashlib.sha256(
        f"{queue}|{message_id}|{attempts}|{failed_at_utc}".encode("utf-8")
    ).hexdigest()
    return f"dlq-{digest[:24]}"


class DlqStore(Protocol):
    def append(self, record: DlqRecord) -> bool: ...
    def records(
        self,
        *,
        limit: int = 50,
        queue: str | None = None,
        reason: str | None = None,
        include_replayed: bool = False,
    ) -> list[DlqRecord]: ...
    def get(self, record_id: str) -> DlqRecord | None: ...
    def mark_replayed(self, record_id: str, result: str) -> DlqRecord: ...
    def summary(self) -> dict[str, object]: ...


class JsonlDlqStore:
    """Append-only JSONL store with a hard record and byte cap."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_records: int = DEFAULT_MAX_RECORDS,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        if max_records < 1 or max_bytes < 1024:
            raise ValueError("DLQ caps must be positive")
        self.path = Path(path)
        self.max_records = max_records
        self.max_bytes = max_bytes
        self._lock = threading.RLock()
        self._evicted = 0
        self._ids: set[str] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    # -- writes ---------------------------------------------------------
    def append(self, record: DlqRecord) -> bool:
        with self._lock:
            if record.record_id in self._idset():
                return False
            line = json.dumps(record.to_json(), separators=(",", ":"), ensure_ascii=False)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._idset().add(record.record_id)
            self._enforce_caps()
            return True

    def mark_replayed(self, record_id: str, result: str) -> DlqRecord:
        with self._lock:
            items = self._read_all()
            updated: DlqRecord | None = None
            for index, record in enumerate(items):
                if record.record_id != record_id:
                    continue
                updated = replace(
                    record,
                    replayed_at_utc=datetime.now(timezone.utc),
                    replay_count=record.replay_count + 1,
                    replay_result=result,
                )
                items[index] = updated
                break
            if updated is None:
                raise KeyError(f"unknown DLQ record {record_id}")
            self._rewrite(items)
            return updated

    def _enforce_caps(self) -> None:
        if (
            len(self._idset()) <= self.max_records
            and self.path.stat().st_size <= self.max_bytes
        ):
            return
        items = self._read_all()
        kept = items
        if len(items) > self.max_records:
            kept = items[-self.max_records :]
        while kept and self._size_of(kept) > self.max_bytes:
            kept = kept[1:]
        if len(kept) != len(items):
            self._evicted += len(items) - len(kept)
            self._rewrite(kept)
            self._ids = {item.record_id for item in kept}

    def _rewrite(self, items: Sequence[DlqRecord]) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in items:
                handle.write(
                    json.dumps(record.to_json(), separators=(",", ":"), ensure_ascii=False)
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.path)

    # -- reads ----------------------------------------------------------
    def records(
        self,
        *,
        limit: int = 50,
        queue: str | None = None,
        reason: str | None = None,
        include_replayed: bool = False,
    ) -> list[DlqRecord]:
        with self._lock:
            items = self._read_all()
        selected = [
            item
            for item in items
            if (queue is None or item.queue == queue)
            and (reason is None or item.reason == reason)
            and (include_replayed or item.replayed_at_utc is None)
        ]
        return list(reversed(selected))[: max(0, limit)]

    def get(self, record_id: str) -> DlqRecord | None:
        with self._lock:
            for record in self._read_all():
                if record.record_id == record_id:
                    return record
        return None

    def summary(self) -> dict[str, object]:
        with self._lock:
            items = self._read_all()
        by_reason: dict[str, int] = {}
        by_queue: dict[str, int] = {}
        for item in items:
            by_reason[item.reason] = by_reason.get(item.reason, 0) + 1
            by_queue[item.queue] = by_queue.get(item.queue, 0) + 1
        return {
            "path": str(self.path),
            "records": len(items),
            "pending": sum(1 for item in items if item.replayed_at_utc is None),
            "replayed": sum(1 for item in items if item.replayed_at_utc is not None),
            "evicted_total": self._evicted,
            "by_reason": by_reason,
            "by_queue": by_queue,
            "bytes": self.path.stat().st_size if self.path.exists() else 0,
        }

    def _idset(self) -> set[str]:
        if self._ids is None:
            self._ids = {item.record_id for item in self._read_all()}
        return self._ids

    def _read_all(self) -> list[DlqRecord]:
        if not self.path.exists():
            return []
        items: list[DlqRecord] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(DlqRecord.from_json(json.loads(line)))
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    # A kill during append can leave one partial line. Keep the rest.
                    continue
        return items

    @staticmethod
    def _size_of(items: Sequence[DlqRecord]) -> int:
        return sum(
            len(json.dumps(item.to_json(), separators=(",", ":"), ensure_ascii=False)) + 1
            for item in items
        )


ReplaySink = Callable[[Mapping[str, Any]], str | None]


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    record_id: str
    replayed: bool
    reason: str
    record: DlqRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "replayed": self.replayed,
            "reason": self.reason,
            "record": self.record.to_json() if self.record else None,
        }


class DlqService:
    """Drain broker DLQs into the store; inspect and replay from one place."""

    def __init__(self, store: DlqStore, *, registry: MetricsRegistry | None = None) -> None:
        self.store = store
        self.registry = registry
        self._sink: ReplaySink | None = None

    def set_replay_sink(self, sink: ReplaySink | None) -> None:
        self._sink = sink

    @property
    def replay_available(self) -> bool:
        return self._sink is not None

    def capture_broker(self, broker: Any, queues: Iterable[str]) -> int:
        """Persist every broker DLQ entry. Idempotent by record id."""

        captured = 0
        for queue in queues:
            for entry in broker.dlq_entries(queue):
                if self.capture_entry(entry):
                    captured += 1
        return captured

    def capture_entry(self, entry: DlqEntry) -> bool:
        envelope = entry.envelope
        failed_at = entry.failed_at_utc.astimezone(timezone.utc)
        message_id = envelope.meta.message_id
        record_id = record_id_for(
            envelope.queue, message_id, entry.attempts, failed_at.isoformat()
        )
        record = DlqRecord(
            record_id=record_id,
            queue=envelope.queue,
            reason=entry.reason,
            attempts=entry.attempts,
            failed_at_utc=failed_at,
            message_id=message_id,
            trace_id=envelope.meta.trace_id,
            camera_id=envelope.meta.camera_id,
            envelope=envelope.model_dump(mode="json"),
            captured_at_utc=datetime.now(timezone.utc),
        )
        created = self.store.append(record)
        if created:
            self._count("video_dlq_captured_total", {"queue": record.queue})
        return created

    def capture_mapping(
        self,
        *,
        queue: str,
        reason: str,
        attempts: int,
        failed_at_utc: datetime,
        envelope: Mapping[str, Any],
    ) -> bool:
        """Used by the replay/chaos scripts and by tests without a broker."""

        meta = dict(envelope.get("meta") or {})
        failed_at = failed_at_utc.astimezone(timezone.utc)
        message_id = str(meta.get("message_id", ""))
        record = DlqRecord(
            record_id=record_id_for(queue, message_id, attempts, failed_at.isoformat()),
            queue=queue,
            reason=reason,
            attempts=attempts,
            failed_at_utc=failed_at,
            message_id=message_id,
            trace_id=str(meta.get("trace_id", "")),
            camera_id=str(meta.get("camera_id", "")),
            envelope=dict(envelope),
            captured_at_utc=datetime.now(timezone.utc),
        )
        created = self.store.append(record)
        if created:
            self._count("video_dlq_captured_total", {"queue": queue})
        return created

    def inspect(self, **kwargs: Any) -> list[DlqRecord]:
        return self.store.records(**kwargs)

    def replay(self, record_id: str, *, force: bool = False) -> ReplayOutcome:
        record = self.store.get(record_id)
        if record is None:
            self._count("video_dlq_replay_rejected_total", {"reason": "not_found"})
            return ReplayOutcome(record_id=record_id, replayed=False, reason="not_found")
        if record.replayed_at_utc is not None and not force:
            self._count("video_dlq_replay_rejected_total", {"reason": "already_replayed"})
            return ReplayOutcome(
                record_id=record_id,
                replayed=False,
                reason="already_replayed",
                record=record,
            )
        if self._sink is None:
            self._count("video_dlq_replay_rejected_total", {"reason": "sink_unavailable"})
            return ReplayOutcome(
                record_id=record_id,
                replayed=False,
                reason="sink_unavailable",
                record=record,
            )
        queue_envelope = _validate_envelope(record.envelope)
        try:
            result = self._sink(queue_envelope.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001 - sink failure is a replay failure
            self._count("video_dlq_replay_failed_total", {"queue": record.queue})
            raise DlqReplayError(f"replay sink failed: {exc}") from exc
        updated = self.store.mark_replayed(record_id, result or "accepted")
        self._count("video_dlq_replayed_total", {"queue": record.queue})
        return ReplayOutcome(
            record_id=record_id,
            replayed=True,
            reason=result or "accepted",
            record=updated,
        )

    def replay_matching(
        self,
        *,
        queue: str | None = None,
        reason: str | None = None,
        limit: int = 10,
        force: bool = False,
    ) -> list[ReplayOutcome]:
        records = self.store.records(
            limit=limit, queue=queue, reason=reason, include_replayed=False
        )
        return [self.replay(record.record_id, force=force) for record in records]

    def summary(self) -> dict[str, object]:
        data = self.store.summary()
        data["replay_available"] = self.replay_available
        return data

    def render_prometheus(self) -> str:
        data = self.store.summary()
        lines = [
            "# HELP video_dlq_records Durable dead-letter records.",
            "# TYPE video_dlq_records gauge",
            f"video_dlq_records {data['records']}",
            "# HELP video_dlq_pending Dead-letter records not yet replayed.",
            "# TYPE video_dlq_pending gauge",
            f"video_dlq_pending {data['pending']}",
            "# HELP video_dlq_bytes Size of the durable DLQ file.",
            "# TYPE video_dlq_bytes gauge",
            f"video_dlq_bytes {data['bytes']}",
            "# HELP video_dlq_evicted_total Records evicted by the size cap.",
            "# TYPE video_dlq_evicted_total counter",
            f"video_dlq_evicted_total {data['evicted_total']}",
        ]
        lines.append("# HELP video_dlq_records_by_queue Durable records per queue.")
        lines.append("# TYPE video_dlq_records_by_queue gauge")
        for queue, count in sorted((data.get("by_queue") or {}).items()):
            lines.append(f'video_dlq_records_by_queue{{queue="{queue}"}} {count}')
        return "\n".join(lines) + "\n"

    def _count(self, name: str, labels: Mapping[str, str]) -> None:
        if self.registry is not None:
            self.registry.inc(name, labels)


def _validate_envelope(payload: Mapping[str, Any]) -> Any:
    from app.contracts.schemas import QueueEnvelope

    try:
        return QueueEnvelope.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - poison stays visible, never replayed
        raise DlqReplayError(f"invalid envelope: {exc}") from exc
