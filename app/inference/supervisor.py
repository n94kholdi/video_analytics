"""Process supervisor and pinned executor (S6).

One OS process per process role. Each role has its own liveness, readiness,
heartbeat, timeout, and restart. A crash in one role never stops another, and
never stops the gateway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from multiprocessing import get_context
from multiprocessing.connection import Connection
import threading
import time
from typing import Any, Mapping
from uuid import uuid4

from app.inference.config import InferenceConfig


class WorkerUnavailable(RuntimeError):
    """The role process is not ready. The caller should return 503."""


class WorkerCrashed(RuntimeError):
    """The role process died while a job was in flight."""


@dataclass(slots=True)
class WorkerState:
    role: str
    pid: int | None = None
    alive: bool = False
    ready: bool = False
    last_heartbeat: float | None = None
    ready_at: float | None = None
    restarts: int = 0
    last_exit_code: int | None = None
    last_error: str | None = None
    models: Mapping[str, Any] = field(default_factory=dict)
    started_at: float | None = None


class ChildWorker:
    """Parent handle for one role process."""

    def __init__(
        self,
        role: str,
        config: InferenceConfig,
        *,
        adapter_kind: str = "auto",
        auto_restart: bool = True,
        max_restarts: int = 5,
        heartbeat_timeout: float = 15.0,
    ) -> None:
        self.role = role
        self.config = config
        self.adapter_kind = adapter_kind
        self.auto_restart = auto_restart
        self.max_restarts = max_restarts
        self.heartbeat_timeout = heartbeat_timeout
        self.state = WorkerState(role=role)
        self._context = get_context("spawn")
        self._process: Any = None
        self._conn: Connection | None = None
        self._reader: threading.Thread | None = None
        self._pending: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._stop = threading.Event()
        self._ready_event = threading.Event()

    # -- lifecycle ----------------------------------------------------
    def start(self, *, timeout: float = 60.0) -> bool:
        with self._lock:
            if self._process is not None and self._process.is_alive():
                return self._ready_event.is_set()
            parent_conn, child_conn = self._context.Pipe(duplex=True)
            self._conn = parent_conn
            self._ready_event.clear()
            self.state.ready = False
            self.state.started_at = time.time()
            self._process = self._context.Process(
                target=worker_entry,
                args=(
                    self.role,
                    self.config,
                    child_conn,
                    self.adapter_kind,
                    self.config.process_env(self.role),
                ),
                name=f"inference-{self.role}",
                daemon=True,
            )
            self._process.start()
            child_conn.close()
            self.state.pid = self._process.pid
            self.state.alive = True
            self._reader = threading.Thread(
                target=self._read_loop, name=f"reader-{self.role}", daemon=True
            )
            self._reader.start()
        return self._ready_event.wait(timeout)

    def wait_ready(self, timeout: float = 60.0) -> bool:
        return self._ready_event.wait(timeout)

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop.set()
        conn = self._conn
        if conn is not None:
            try:
                conn.send({"type": "stop"})
            except (OSError, BrokenPipeError):
                pass
        process = self._process
        if process is not None:
            process.join(timeout)
            if process.is_alive():
                process.terminate()
                process.join(2.0)
        self.state.alive = False
        self.state.ready = False

    def kill(self) -> None:
        """Test hook: hard-kill the role process, as an OOM would."""

        process = self._process
        if process is not None and process.is_alive():
            process.kill()

    # -- health -------------------------------------------------------
    def alive(self) -> bool:
        process = self._process
        return bool(process is not None and process.is_alive())

    def heartbeat_fresh(self) -> bool:
        last = self.state.last_heartbeat
        return last is not None and (time.time() - last) <= self.heartbeat_timeout

    def live(self) -> bool:
        """Liveness: the process exists. A slow dependency does not fail it."""

        return self.alive()

    def ready(self) -> bool:
        """Readiness: alive, reported ready, and heartbeat fresh."""

        return self.alive() and self._ready_event.is_set() and self.heartbeat_fresh()

    # -- jobs ---------------------------------------------------------
    def execute(
        self, task: str, op: str, payload: Mapping[str, Any], *, timeout: float = 120.0
    ) -> Mapping[str, Any]:
        if not self.ready():
            raise WorkerUnavailable(f"{self.role}: worker not ready")
        conn = self._conn
        if conn is None:
            raise WorkerUnavailable(f"{self.role}: no pipe")
        job_id = uuid4().hex
        event = threading.Event()
        box: dict[str, Any] = {}
        with self._lock:
            self._pending[job_id] = (event, box)
        try:
            with self._request_lock:
                conn.send(
                    {"type": "job", "id": job_id, "task": task, "op": op, "payload": dict(payload)}
                )
                if not event.wait(timeout):
                    raise TimeoutError(f"{self.role}: job {job_id} timed out after {timeout}s")
        except (BrokenPipeError, OSError) as exc:
            raise WorkerCrashed(f"{self.role}: pipe closed ({exc})") from exc
        finally:
            with self._lock:
                self._pending.pop(job_id, None)
        if not box.get("ok"):
            raise WorkerCrashed(str(box.get("error") or f"{self.role}: job failed"))
        return dict(box.get("data") or {})

    def status(self) -> dict[str, Any]:
        gpus = sorted(
            {gpu for task in self.config.tasks(self.role) for gpu in self.config.model(task).gpus}
        )
        return {
            "role": self.role,
            "pid": self.state.pid,
            "alive": self.alive(),
            "ready": self.ready(),
            "live": self.live(),
            "restarts": self.state.restarts,
            "last_exit_code": self.state.last_exit_code,
            "last_error": self.state.last_error,
            "last_heartbeat": self.state.last_heartbeat,
            "models": dict(self.state.models),
            "gpus": gpus,
        }

    # -- internals ----------------------------------------------------
    def _read_loop(self) -> None:
        conn = self._conn
        assert conn is not None
        while True:
            try:
                message = conn.recv()
            except (EOFError, OSError):
                self._on_exit()
                return
            kind = message.get("type")
            if kind == "heartbeat":
                self.state.last_heartbeat = float(message.get("ts") or time.time())
            elif kind == "ready":
                self.state.ready = True
                self.state.models = dict(message.get("models") or {})
                self.state.last_heartbeat = time.time()
                self.state.ready_at = time.time()
                self._ready_event.set()
            elif kind == "result":
                with self._lock:
                    entry = self._pending.get(str(message.get("id")))
                if entry is not None:
                    event, box = entry
                    box.update(message)
                    event.set()
            elif kind == "fatal":
                self.state.last_error = str(message.get("error"))
                with self._lock:
                    pending = list(self._pending.values())
                for event, box in pending:
                    box.update({"ok": False, "error": self.state.last_error})
                    event.set()

    def _on_exit(self) -> None:
        process = self._process
        code = None
        if process is not None:
            try:
                code = process.exitcode
            except Exception:  # noqa: BLE001
                code = None
        self.state.alive = False
        self.state.ready = False
        self.state.last_exit_code = code
        self._ready_event.clear()
        with self._lock:
            pending = list(self._pending.values())
        for event, box in pending:
            box.update({"ok": False, "error": f"{self.role}: worker exited (code {code})"})
            event.set()
        if self.auto_restart and not self._stop.is_set():
            self._restart()

    def _restart(self) -> None:
        while self.state.restarts < self.max_restarts and not self._stop.is_set():
            self.state.restarts += 1
            delay = min(8.0, 0.5 * 2 ** (self.state.restarts - 1))
            if self._stop.wait(delay):
                return
            if self.start(timeout=60.0):
                return


def worker_entry(
    role: str,
    config: InferenceConfig,
    conn: Connection,
    adapter_kind: str,
    pinned_env: Mapping[str, str],
) -> None:
    from app.inference.worker import worker_main

    worker_main(role, config, conn, adapter_kind=adapter_kind, pinned_env=pinned_env)


class WorkerSupervisor:
    """Owns one ``ChildWorker`` per process role."""

    def __init__(
        self,
        config: InferenceConfig,
        *,
        adapter_kind: str = "auto",
        auto_restart: bool = True,
    ) -> None:
        self.config = config
        self.children: dict[str, ChildWorker] = {
            role: ChildWorker(
                role, config, adapter_kind=adapter_kind, auto_restart=auto_restart
            )
            for role in sorted({model.process for model in config.models.values()})
        }

    def start(self, *, timeout: float = 60.0) -> dict[str, bool]:
        results: dict[str, bool] = {}
        threads: list[tuple[str, threading.Thread]] = []

        def boot(role: str, worker: ChildWorker) -> None:
            results[role] = worker.start(timeout=timeout)

        for role, worker in self.children.items():
            thread = threading.Thread(target=boot, args=(role, worker), name=f"boot-{role}")
            thread.start()
            threads.append((role, thread))
        for _, thread in threads:
            thread.join(timeout + 5)
        return results

    def stop(self) -> None:
        for worker in self.children.values():
            worker.stop()

    def ready(self, role: str) -> bool:
        worker = self.children.get(role)
        return bool(worker is not None and worker.ready())

    def live(self, role: str) -> bool:
        worker = self.children.get(role)
        return bool(worker is not None and worker.live())

    def execute(self, task: str, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        model = self.config.model(task)
        worker = self.children[model.process]
        timeout = max(1.0, model.deadline_ms / 1000.0)
        return worker.execute(task, op, payload, timeout=timeout)

    def kill(self, role: str) -> None:
        self.children[role].kill()

    def status(self) -> dict[str, Any]:
        return {role: worker.status() for role, worker in self.children.items()}


class SupervisedExecutor:
    """``JobExecutor`` backed by the supervisor. Used by the VLM gateway."""

    def __init__(self, config: InferenceConfig, supervisor: WorkerSupervisor) -> None:
        self.config = config
        self.supervisor = supervisor

    def start(self) -> dict[str, bool]:
        """Boot every role process. A failed role does not block the others."""

        return self.supervisor.start(timeout=120.0)

    def execute(self, task: str, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self.supervisor.execute(task, op, payload)

    def ready(self, task: str) -> bool:
        return self.supervisor.ready(self.config.model(task).process)

    def status(self) -> Mapping[str, Any]:
        return {"kind": "process", "workers": self.supervisor.status()}

    def stop(self) -> None:
        self.supervisor.stop()
