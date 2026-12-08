"""Ingest gateway: one RTSP consumer per camera, bounded ring, frame refs.

The gateway is the only component that opens an RTSP session. Light, incident,
and fruit consumers ask for a frame reference through :mod:`app.ingest.tap`.

Rollback: everything here is inert while ``VIDEO_ANALYTICS_INGEST_ENABLED`` is
false. Approval: see ``docs/architecture/adr/ADR-007-ingest.md``.
"""

from app.ingest.config import IngestSettings
from app.ingest.frame import FrameRef
from app.ingest.gateway import FrameGateway, GatewayError
from app.ingest.ring import FrameRing

__all__ = [
    "FrameGateway",
    "FrameRef",
    "FrameRing",
    "GatewayError",
    "IngestSettings",
]
