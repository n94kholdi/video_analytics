"""Evidence window contract for an incident trigger.

Target state (S7): the ingest gateway keeps a bounded ring buffer, and the VLM
reads a window of frames that already exist in shared memory. This module
defines that contract now, and a temporary provider that points at the current
live source when no ring buffer exists yet.

Contract boundary note: ``TriggerEvent.evidence`` only accepts stored
``ArtifactRef`` objects (uri + bytes + sha256 + retention class). A live stream
has none of those, so a current-source window is carried beside the event, not
inside it. Adding a first-class ``evidence_window`` field to ``TriggerEvent`` is
a schema change and needs approval before it ships (see ADR-004).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal, Protocol

EvidenceSource = Literal["ring_buffer", "current_source"]


@dataclass(frozen=True, slots=True)
class EvidenceWindow:
    """A bounded time window the VLM may sample.

    ``frames`` is the number of frames the window can provide, not a promise
    that all of them are distinct. ``ready`` is true only for a ring buffer that
    has already served this camera.
    """

    camera_id: str
    start_utc: datetime
    end_utc: datetime
    source_kind: EvidenceSource
    frames: int
    ready: bool = False
    stream_uri: str | None = None
    frame_uris: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("evidence camera_id must not be empty")
        if self.start_utc.tzinfo is None or self.end_utc.tzinfo is None:
            raise ValueError("evidence window bounds must be timezone-aware")
        if self.end_utc < self.start_utc:
            raise ValueError("evidence window end must not precede start")
        if self.frames < 1:
            raise ValueError("evidence window needs at least one frame")
        if self.source_kind == "current_source" and not self.stream_uri:
            raise ValueError("current_source evidence needs a stream_uri")
        if self.ready and self.source_kind != "ring_buffer":
            raise ValueError("only a ring buffer window can be ready")

    @property
    def duration_seconds(self) -> float:
        return (self.end_utc - self.start_utc).total_seconds()


class EvidenceProvider(Protocol):
    """Source of a window. Returning ``None`` means "not available now"."""

    def window(
        self, camera_id: str, start_utc: datetime, end_utc: datetime, frames: int
    ) -> EvidenceWindow | None: ...


@dataclass(frozen=True, slots=True)
class CurrentSourceEvidence:
    """Temporary provider: the VLM samples the live source itself (today's path).

    This reproduces ``extract_stream_frames`` behaviour without putting the
    decision in the insights service. It is a stopgap until S7 lands.
    """

    stream_uri_for: Callable[[str], str | None]

    def window(
        self, camera_id: str, start_utc: datetime, end_utc: datetime, frames: int
    ) -> EvidenceWindow | None:
        stream_uri = self.stream_uri_for(camera_id)
        if not stream_uri:
            return None
        return EvidenceWindow(
            camera_id=camera_id,
            start_utc=start_utc.astimezone(timezone.utc),
            end_utc=end_utc.astimezone(timezone.utc),
            source_kind="current_source",
            frames=max(1, frames),
            ready=False,
            stream_uri=stream_uri,
        )


@dataclass(frozen=True, slots=True)
class RingBufferEvidence:
    """Provider over the future ingest gateway ring buffer."""

    window_for: Callable[[str, datetime, datetime, int], EvidenceWindow | None]

    def window(
        self, camera_id: str, start_utc: datetime, end_utc: datetime, frames: int
    ) -> EvidenceWindow | None:
        window = self.window_for(camera_id, start_utc, end_utc, frames)
        if window is None:
            return None
        return window if window.ready else None


def default_window(
    captured_at_utc: datetime, *, span_seconds: float = 6.0, frames: int = 8
) -> tuple[datetime, datetime]:
    """Window that ends at the captured instant and looks back ``span_seconds``."""

    if span_seconds <= 0:
        raise ValueError("span_seconds must be > 0")
    end = captured_at_utc.astimezone(timezone.utc)
    return end - timedelta(seconds=span_seconds), end


def resolve_evidence_window(
    *,
    camera_id: str,
    captured_at_utc: datetime,
    frames: int,
    ring_buffer: EvidenceProvider | None = None,
    current_source: EvidenceProvider | None = None,
    span_seconds: float = 6.0,
) -> EvidenceWindow | None:
    """Prefer the ring buffer; fall back to the current source, then to nothing."""

    start, end = default_window(captured_at_utc, span_seconds=span_seconds, frames=frames)
    if ring_buffer is not None:
        window = ring_buffer.window(camera_id, start, end, frames)
        if window is not None and window.ready:
            return window
    if current_source is not None:
        return current_source.window(camera_id, start, end, frames)
    return None
