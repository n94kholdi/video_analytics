"""Child process that hosts one process role's resident models (S6).

The child pins its own GPUs from the parent-provided environment, loads every
model once, warms up, reports ready, and then executes jobs one at a time. A
crash here is isolated from the parent and from every other role process.
"""

from __future__ import annotations

from multiprocessing.connection import Connection
import os
import threading
import time
from typing import Any, Mapping

from app.inference.adapters import Adapter, VlmAdapter
from app.inference.config import InferenceConfig
from app.inference.residency import ResidencyError, ResidentRegistry

HEARTBEAT_SECONDS = 2.0


def build_adapters(config: InferenceConfig, adapter_kind: str) -> dict[str, Adapter]:
    """Build one adapter per resident model key for this role."""

    adapters: dict[str, Adapter] = {}
    for key in config.model_keys():
        if adapter_kind == "fake":
            from app.inference.testing import FakeAdapter

            adapters[key] = FakeAdapter(task=key)
            continue
        if key == "vlm":
            adapters[key] = VlmAdapter(
                _local_vlm_service(),
                unload_after_job=config.unload_after_job,
            )
            continue
        raise ResidencyError(
            f"{key}: no adapter in this image; run it in its own process role"
        )
    return adapters


def _local_vlm_service() -> Any:
    from app.insights import VideoInsightService

    return VideoInsightService()


class _Sender:
    """Serialize writes to one duplex pipe."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._lock = threading.Lock()

    def send(self, message: Mapping[str, Any]) -> None:
        with self._lock:
            try:
                self._conn.send(dict(message))
            except (BrokenPipeError, OSError):
                pass


def worker_main(
    role: str,
    config: InferenceConfig,
    conn: Connection,
    *,
    adapter_kind: str = "auto",
    pinned_env: Mapping[str, str] | None = None,
) -> int:
    """Child entry point. Returns a process exit code."""

    return code_for_role(role, config, conn, adapter_kind, pinned_env)


def code_for_role(
    role: str,
    config: InferenceConfig,
    conn: Connection,
    adapter_kind: str,
    pinned_env: Mapping[str, str] | None,
) -> int:
    if pinned_env:
        os.environ.update({str(key): str(value) for key, value in pinned_env.items()})

    sender = _Sender(conn)
    try:
        adapters = build_adapters(config, adapter_kind)
        registry = ResidentRegistry(allow_job_release=config.unload_after_job)
        for key, adapter in adapters.items():
            adapter.task = key
            registry.register(adapter)
        # Sequential release loads per job; a startup load would hold the model.
        if not config.unload_after_job:
            registry.load_all(config.warmup_iterations)
    except Exception as exc:  # noqa: BLE001 - parent must see the reason
        sender.send({"type": "fatal", "role": role, "error": f"{type(exc).__name__}: {exc}"})
        return 3

    sender.send(
        {
            "type": "ready",
            "role": role,
            "pid": os.getpid(),
            "models": registry.describe(),
        }
    )

    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            sender.send({"type": "heartbeat", "role": role, "ts": time.time()})

    beat = threading.Thread(target=heartbeat, name=f"heartbeat-{role}", daemon=True)
    beat.start()

    try:
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                break
            kind = message.get("type")
            if kind == "stop":
                sender.send({"type": "stopped", "role": role})
                break
            if kind != "job":
                continue
            job_id = message.get("id")
            task = str(message.get("task"))
            op = str(message.get("op"))
            payload = dict(message.get("payload") or {})
            if op == "crash_process":
                # Deliberate hard crash used by the isolation test.
                os._exit(9)
            try:
                key = config.model(task).model_key
                if config.unload_after_job and key in registry.tasks():
                    registry.load(key, warmup_iterations=0)
                try:
                    data = registry.adapter(key).execute(op, payload)
                finally:
                    if config.unload_after_job and key in registry.tasks():
                        registry.unload(key, reason="job")
                reply: dict[str, Any] = {"type": "result", "id": job_id, "ok": True, "data": data}
            except BaseException as exc:  # noqa: BLE001 - per-job failure only
                reply = {
                    "type": "result",
                    "id": job_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            sender.send(reply)
    finally:
        stop.set()
    return 0
