"""HTTP surface for the degradation ladder."""

from __future__ import annotations

from typing import Annotated, Callable

from fastapi import APIRouter, Depends, Header

from app.degradation.runtime import DegradationController, controller as default_controller
from app.observability.api import _read_key, _write_key


ControllerProvider = Callable[[], DegradationController]


def create_degradation_router(
    *,
    controller_provider: ControllerProvider = default_controller,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/degradation", tags=["degradation"])

    @router.get("/status")
    def degradation_status(
        _: Annotated[None, Depends(_read_key)],
    ) -> dict[str, object]:
        return {"data": controller_provider().status()}

    @router.post("/reset")
    def degradation_reset(
        _: Annotated[None, Depends(_write_key)],
        reason: Annotated[str, Header(alias="X-Degradation-Reason")] = "operator_rollback",
    ) -> dict[str, object]:
        """One action: return to the base workload and reset the ladder."""

        decision = controller_provider().reset(reason=reason[:64] or "operator_rollback")
        return {"data": decision.to_dict()}

    return router
