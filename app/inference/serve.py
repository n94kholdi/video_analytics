"""Inference gateway for the heavy GPU host (S6).

Runs as its own service. The parent process owns the HTTP surface, the bounded
gates, and the priority policy. Each model role runs in a pinned child process.

    python -m app.inference.serve --role vlm

Endpoints:
    POST /v1/infer    one job, routed by task
    GET  /healthz     liveness  (process and gateway only)
    GET  /readyz      readiness (resident models warmed and heartbeat fresh)
    GET  /status      residency, gates, workers, GPU map
    GET  /metrics     Prometheus text
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from app.inference.codec import decode_payload
from app.inference.config import ConfigError, InferenceConfig, load_inference_config
from app.inference.runtime import InferenceError, InferenceService, InferenceTimeout, InferenceUnavailable
from app.inference.supervisor import SupervisedExecutor, WorkerCrashed, WorkerSupervisor, WorkerUnavailable


class InferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1, max_length=64)
    op: str = Field(min_length=1, max_length=64)
    payload: dict[str, Any] = Field(default_factory=dict)
    deadline_ms: int | None = Field(default=None, gt=0, le=900_000)


def _adapter_kind() -> str:
    raw = (os.environ.get("INFERENCE_ADAPTER") or "auto").strip().lower()
    return "fake" if raw == "fake" else "auto"


def build_service(config: InferenceConfig) -> InferenceService:
    supervisor = WorkerSupervisor(config, adapter_kind=_adapter_kind())
    service = InferenceService(config, SupervisedExecutor(config, supervisor))
    return service


def create_app(config: InferenceConfig | None = None, service: InferenceService | None = None) -> FastAPI:
    resolved = config or load_inference_config()
    runtime = service or build_service(resolved)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        starter = getattr(runtime.executor, "start", None)
        if callable(starter):
            starter()
        runtime.start()
        yield
        runtime.stop(reason="shutdown")
    app = FastAPI(title="Tarebar Inference Gateway", version="1.0.0", lifespan=lifespan)
    app.state.inference = runtime

    @app.post("/v1/infer")
    def infer(request: InferRequest) -> dict[str, Any]:
        try:
            payload = decode_payload(request.payload)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"invalid frame payload: {exc}") from exc
        try:
            result = runtime.submit(
                request.task, request.op, payload, deadline_ms=request.deadline_ms
            )
        except ConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InferenceTimeout as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except (InferenceUnavailable, InferenceError, WorkerUnavailable, WorkerCrashed) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "data": dict(result.data),
            "queue_ms": result.queue_ms,
            "run_ms": result.run_ms,
            "task": result.task,
        }

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "role": resolved.role, "live": True}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        state = runtime.status()
        ready = bool(state["ready"])
        return {"status": "ready" if ready else "not-ready", "ready": ready, "worker_ready": ready}

    @app.get("/status")
    def status() -> dict[str, Any]:
        state = runtime.status()
        state["config"] = resolved.status()
        return {"data": state}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return runtime.render_prometheus()

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default=None, help="process role: vlm, sam, light, all")
    parser.add_argument("--host", default=os.environ.get("INFERENCE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("INFERENCE_PORT", "8020")))
    args = parser.parse_args(argv)
    if args.role:
        os.environ["INFERENCE_ROLE"] = args.role
    config = load_inference_config()
    app = create_app(config)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
