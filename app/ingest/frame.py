"""Frame reference contract.

Pixels never travel in the message. A consumer receives a reference plus the
timestamps it needs to judge freshness: UTC capture time for storage and
monotonic capture time for latency. Both come from the ingest owner, so a
consumer that merely reads the ring cannot invent a "capture time" from its own
processing clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from time import monotonic
import uuid


@dataclass(frozen=True, slots=True)
class FrameRef:
    """Metadata for one frame that already exists in the gateway ring buffer."""

    camera_id: str
    sequence: int
    captured_at_utc: datetime
    monotonic_ts: float
    width: int
    height: int
    nbytes: int
    ttl_ms: int
    decode_backend: str
    pixel_format: str = "bgr24"
    trace_id: str = ""
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("frame_ref_camera_id_empty")
        if self.sequence < 0:
            raise ValueError("frame_ref_sequence_negative")
        if self.captured_at_utc.tzinfo is None:
            raise ValueError("frame_ref_captured_at_must_be_aware")
        if self.monotonic_ts < 0:
            raise ValueError("frame_ref_monotonic_negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("frame_ref_dimensions_invalid")
        if self.nbytes <= 0:
            raise ValueError("frame_ref_bytes_invalid")
        if self.ttl_ms <= 0:
            raise ValueError("frame_ref_ttl_invalid")

    @property
    def age_ms(self) -> float:
        """Age at read time, measured on the monotonic clock."""

        return max(0.0, (monotonic() - self.monotonic_ts) * 1000.0)

    def age_at(self, now_monotonic: float) -> float:
        return max(0.0, (now_monotonic - self.monotonic_ts) * 1000.0)

    def is_expired(self, now_monotonic: float | None = None) -> bool:
        now = monotonic() if now_monotonic is None else now_monotonic
        return self.age_at(now) > self.ttl_ms

    def uri(self, base: str = "") -> str:
        """Reference URI. Bytes are fetched by sequence, never inlined."""

        root = base.rstrip("/")
        return f"{root}/api/v1/ingest/cameras/{self.camera_id}/frames/{self.sequence}"

    def as_dict(self, *, now_monotonic: float | None = None) -> dict[str, object]:
        now = monotonic() if now_monotonic is None else now_monotonic
        return {
            "schema_version": self.schema_version,
            "camera_id": self.camera_id,
            "sequence": self.sequence,
            "captured_at_utc": self.captured_at_utc.astimezone(timezone.utc).isoformat(),
            "monotonic_ts": self.monotonic_ts,
            "frame_age_ms": round(self.age_at(now), 3),
            "ttl_ms": self.ttl_ms,
            "width": self.width,
            "height": self.height,
            "bytes": self.nbytes,
            "pixel_format": self.pixel_format,
            "decode_backend": self.decode_backend,
            "trace_id": self.trace_id,
            "frame_uri": self.uri(),
        }

    @classmethod
    def create(
        cls,
        *,
        camera_id: str,
        sequence: int,
        width: int,
        height: int,
        nbytes: int,
        ttl_ms: int,
        decode_backend: str,
        captured_at_utc: datetime | None = None,
        monotonic_ts: float | None = None,
        trace_id: str | None = None,
        pixel_format: str = "bgr24",
    ) -> "FrameRef":
        now = monotonic()
        return cls(
            camera_id=camera_id,
            sequence=sequence,
            captured_at_utc=(
                captured_at_utc
                if captured_at_utc is not None
                else datetime.now(timezone.utc)
            ),
            monotonic_ts=monotonic_ts if monotonic_ts is not None else now,
            width=width,
            height=height,
            nbytes=nbytes,
            ttl_ms=ttl_ms,
            decode_backend=decode_backend,
            pixel_format=pixel_format,
            trace_id=trace_id or uuid.uuid4().hex,
        )


def frame_ref_from_payload(payload: dict[str, object]) -> FrameRef:
    """Rebuild a ref received over HTTP. Rejects a malformed payload."""

    try:
        captured = payload["captured_at_utc"]
        if not isinstance(captured, str):
            raise ValueError("captured_at_utc")
        return FrameRef(
            camera_id=str(payload["camera_id"]),
            sequence=int(payload["sequence"]),  # type: ignore[arg-type]
            captured_at_utc=datetime.fromisoformat(captured),
            monotonic_ts=float(payload["monotonic_ts"]),  # type: ignore[arg-type]
            width=int(payload["width"]),  # type: ignore[arg-type]
            height=int(payload["height"]),  # type: ignore[arg-type]
            nbytes=int(payload["bytes"]),  # type: ignore[arg-type]
            ttl_ms=int(payload["ttl_ms"]),  # type: ignore[arg-type]
            decode_backend=str(payload.get("decode_backend") or "unknown"),
            pixel_format=str(payload.get("pixel_format") or "bgr24"),
            trace_id=str(payload.get("trace_id") or ""),
            schema_version=str(payload.get("schema_version") or "1.0"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"frame_ref_payload_invalid: {exc}") from exc
