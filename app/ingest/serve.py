"""ASGI entry point for the standalone ingest gateway service."""

from __future__ import annotations

from app.ingest.service import create_app

app = create_app()

__all__ = ["app"]
