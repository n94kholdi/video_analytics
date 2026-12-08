"""Chaos 4: one camera dies at the stream level.

The breaker isolates it, the other cameras keep processing, readiness is
unchanged, and the storage tree gets no skipped frames.
"""

from __future__ import annotations

import sys
from pathlib import Path
import threading
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.chaos._harness import (  # noqa: E402
    build_runtime,
    cleanup,
    emit,
    scrape,
    summary,
    workspace,
)
from scripts.chaos.kill_worker_test import (  # noqa: E402
    GoodCapture,
    Pipeline,
    camera,
    settings,
)

from app.api import main  # noqa: E402
from app.fleet.worker import CameraWorker  # noqa: E402
from app.storage.policy import audit_tree, offer_skipped_frame  # noqa: E402


def main_test() -> int:
    fleet = settings()
    workers: dict[str, CameraWorker] = {}
    for camera_id in ("cam-1", "cam-2", "cam-3"):
        workers[camera_id] = CameraWorker(
            camera(camera_id),
            fleet,
            detector=object(),
            detector_lock=threading.Lock(),
            capture_factory=lambda url: GoodCapture(),
            pipeline=Pipeline(),
        )

    def refuse(url: str) -> object:
        raise TimeoutError("stream open timeout")

    workers["cam-dead"] = CameraWorker(
        camera("cam-dead"),
        fleet,
        detector=object(),
        detector_lock=threading.Lock(),
        capture_factory=refuse,
        pipeline=Pipeline(),
    )
    for worker in workers.values():
        worker.start()
    try:
        sleep(0.2)
        snapshots = {camera_id: worker.snapshot() for camera_id, worker in workers.items()}
        healthy = {
            camera_id: worker.processed_frames
            for camera_id, worker in workers.items()
            if camera_id != "cam-dead"
        }
        dead = workers["cam-dead"]
        dead_state = dead.breaker.state
    finally:
        for worker in workers.values():
            worker.stop(timeout=1.0)

    fleet_snapshot = {
        "enabled": True,
        "cameras": len(snapshots),
        "running": sum(
            1
            for item in snapshots.values()
            if item["status"] in {"running", "connected", "starting"}
        ),
        "circuitOpen": sum(
            1 for item in snapshots.values() if item["circuit"]["state"] == "open"
        ),
        "workers": [
            {**item, "cameraId": camera_id}
            for camera_id, item in snapshots.items()
        ],
    }
    original_health = main.analytics_repository.health
    original_ready = main.inference_backend.ready
    original_fleet = main.fleet_supervisor.status
    main.analytics_repository.health = lambda: True  # type: ignore[assignment]
    main.inference_backend.ready = lambda: True  # type: ignore[assignment]
    main.fleet_supervisor.status = lambda: fleet_snapshot  # type: ignore[assignment]
    try:
        readiness = main.readiness()
    finally:
        main.analytics_repository.health = original_health  # type: ignore[assignment]
        main.inference_backend.ready = original_ready  # type: ignore[assignment]
        main.fleet_supervisor.status = original_fleet  # type: ignore[assignment]

    base = workspace("camera-fail")
    storage_root = base / "artifacts"
    policy = build_runtime(base).storage_policy
    for _ in range(50):
        offer_skipped_frame(
            storage_root,
            camera_id="cam-1",
            run_id="run-1",
            stage="count",
            policy=policy,
        )
    audit = audit_tree(storage_root).to_dict()

    runtime = build_runtime(base)
    text = scrape(runtime, fleet_snapshot=fleet_snapshot)
    observed = summary(text)
    cleanup(base)

    payload = {
        "test": "camera_fail",
        "summary": "One stream times out. Its breaker opens, the other cameras keep processing, readiness is unchanged, and skipped frames never reach storage.",
        "cameras": snapshots,
        "healthy_frames": healthy,
        "dead_camera_breaker": dead_state,
        "readiness": readiness,
        "storage_audit": audit,
        "metrics": observed,
        "gate": {
            "service_ready_despite_camera_failure": readiness["ready"] is True,
            "other_cameras_processing": all(count > 0 for count in healthy.values()),
            "failed_camera_isolated": dead_state == "open",
            "readiness_reports_circuit": readiness["camera_circuit_open"] >= 1,
            "no_skipped_frames_stored": audit["ok"] and audit["artifacts"] == 0,
            "scrape_valid": bool(observed),
        },
    }
    return emit("camera_fail", payload)


if __name__ == "__main__":
    raise SystemExit(main_test())
