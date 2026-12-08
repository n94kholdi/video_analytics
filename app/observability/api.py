"""HTTP surface for observability: status, alerts, and DLQ inspection/replay."""

from __future__ import annotations

import hmac
import os
from typing import Annotated, Callable, Mapping

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field

from app.observability.dlq import DlqReplayError
from app.observability.runtime import ObservabilityRuntime, runtime as default_runtime
from app.observability.registry import MetricContractError


def _authorized(provided: str | None, variable: str) -> bool:
    expected = os.environ.get(variable)
    return expected is None or (provided is not None and hmac.compare_digest(provided, expected))


def _read_key(key: Annotated[str | None, Header(alias="X-Analytics-Key")] = None) -> None:
    if not _authorized(key, "OBSERVABILITY_READ_KEY") and not _authorized(
        key, "ANALYTICS_READ_KEY"
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid read key")


def _write_key(key: Annotated[str | None, Header(alias="X-Observability-Key")] = None) -> None:
    if not _authorized(key, "OBSERVABILITY_WRITE_KEY"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid write key")


class ReplayRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: bool = False
    dry_run: bool = False


class ReplayBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queue: str | None = Field(default=None, max_length=64)
    reason: str | None = Field(default=None, max_length=64)
    limit: int = Field(default=10, ge=1, le=100)
    force: bool = False
    dry_run: bool = False


QueueProvider = Callable[[], list]
FleetProvider = Callable[[], Mapping[str, object]]
RuntimeProvider = Callable[[], ObservabilityRuntime]


def create_observability_router(
    *,
    runtime_provider: RuntimeProvider = default_runtime,
    queue_provider: QueueProvider | None = None,
    fleet_provider: FleetProvider | None = None,
) -> APIRouter:
    # A fresh router per call: main and the tests each mount their own copy.
    router = APIRouter(prefix="/api/v1")

    def queues() -> list:
        if queue_provider is not None:
            return queue_provider()
        from app.queue import queue_metrics

        return list(queue_metrics.snapshots())

    def fleet() -> Mapping[str, object]:
        if fleet_provider is not None:
            return fleet_provider()
        return {}

    @router.get("/observability/status")
    def observability_status(
        _: Annotated[None, Depends(_read_key)],
    ) -> dict[str, object]:
        state = runtime_provider().status(
            queue_snapshots=queues(), fleet_snapshot=fleet()
        )
        return {"data": state}

    @router.get("/observability/alerts")
    def observability_alerts(
        _: Annotated[None, Depends(_read_key)],
    ) -> dict[str, object]:
        state = runtime_provider().alerts.summary()
        return {"data": state}

    @router.get("/dlq")
    def list_dlq(
        _: Annotated[None, Depends(_read_key)],
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        queue: Annotated[str | None, Query(max_length=64)] = None,
        reason: Annotated[str | None, Query(max_length=64)] = None,
        include_replayed: bool = False,
    ) -> dict[str, object]:
        service = runtime_provider().dlq
        records = service.inspect(
            limit=limit,
            queue=queue,
            reason=reason,
            include_replayed=include_replayed,
        )
        return {
            "data": {
                "records": [record.to_json() for record in records],
                "summary": service.summary(),
                "replay_available": service.replay_available,
            }
        }

    @router.get("/dlq/{record_id}")
    def get_dlq(
        record_id: str,
        _: Annotated[None, Depends(_read_key)],
    ) -> dict[str, object]:
        record = runtime_provider().dlq.store.get(record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown DLQ record")
        return {"data": record.to_json()}

    @router.post("/dlq/{record_id}/replay")
    def replay_dlq(
        record_id: str,
        request: ReplayRequest,
        _: Annotated[None, Depends(_write_key)],
    ) -> dict[str, object]:
        service = runtime_provider().dlq
        record = service.store.get(record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown DLQ record")
        if request.dry_run:
            try:
                from app.contracts.schemas import QueueEnvelope

                QueueEnvelope.model_validate(record.envelope)
            except Exception as exc:  # noqa: BLE001 - report the poison, do not replay it
                raise HTTPException(status_code=422, detail=f"invalid envelope: {exc}") from exc
            return {
                "data": {
                    "record_id": record_id,
                    "dry_run": True,
                    "would_replay": True,
                    "already_replayed": record.replayed_at_utc is not None,
                }
            }
        if not service.replay_available:
            raise HTTPException(
                status_code=409,
                detail="replay_sink_unavailable: attach a broker sink or use dry_run",
            )
        try:
            outcome = service.replay(record_id, force=request.force)
        except DlqReplayError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not outcome.replayed:
            raise HTTPException(status_code=409, detail=outcome.reason)
        return {"data": outcome.to_dict()}

    @router.post("/dlq/replay")
    def replay_dlq_batch(
        request: ReplayBatchRequest = Body(default_factory=ReplayBatchRequest),
        _: Annotated[None, Depends(_write_key)] = None,
    ) -> dict[str, object]:
        service = runtime_provider().dlq
        records = service.inspect(
            limit=request.limit, queue=request.queue, reason=request.reason
        )
        if request.dry_run:
            return {
                "data": {
                    "dry_run": True,
                    "count": len(records),
                    "records": [record.record_id for record in records],
                }
            }
        if not service.replay_available:
            raise HTTPException(
                status_code=409,
                detail="replay_sink_unavailable: attach a broker sink or use dry_run",
            )
        outcomes = service.replay_matching(
            queue=request.queue,
            reason=request.reason,
            limit=request.limit,
            force=request.force,
        )
        return {"data": {"outcomes": [outcome.to_dict() for outcome in outcomes]}}

    return router


def render_or_500(runtime: ObservabilityRuntime, **kwargs: object) -> str:
    """Shared by main's /metrics. A broken scrape is loud, not silently partial."""

    try:
        return runtime.stage_metrics(**kwargs)  # type: ignore[arg-type]
    except MetricContractError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
