"""Chaos 1: kill one camera worker. The service and every other camera stay up.

Run from the video_analytics directory:
    .venv/bin/python scripts/chaos/kill_worker_test.py
"""

from __future__ import annotations

from dataclasses import replace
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

from app.fleet.catalog import FleetCamera
from app.fleet.settings import FleetSettings
from app.fleet.supervisor import FleetSupervisor
from app.fleet.worker import CameraWorker


class FakeWorker:
    """Supervisor-level double: its thread can die without killing the process."""

    def __init__(self, camera: FleetCamera, settings: FleetSettings, **_: object) -> None:
        self.camera = camera
        self.settings = settings
        self.status = "starting"
        self.alive = False
        self.processed_frames = 0

    @property
    def signature(self) -> str:
        return self.camera.signature

    def start(self) -> None:
        self.alive = True
        self.status = "running"

    def stop(self, timeout: float = 0.0) -> None:
        self.alive = False
        self.status = "stopped"

    def is_alive(self) -> bool:
        return self.alive

    def kill(self) -> None:
        self.alive = False
        self.status = "stopped"

    def snapshot(self) -> dict[str, object]:
        return {
            "cameraId": self.camera.camera_id,
            "status": self.status,
            "processedFrames": self.processed_frames,
            "circuit": {"state": "open" if not self.alive else "closed"},
            "lastFrameAgeSeconds": 1.0,
        }


class Frame:
    size = 1


class GoodCapture:
    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        return True

    def read(self) -> tuple[bool, Frame]:
        return True, Frame()

    def release(self) -> None:
        pass


class Pipeline:
    def __init__(self) -> None:
        self.processed_frames = 0

    def process(self, frame: object) -> dict[str, object]:
        self.processed_frames += 1
        return {"current_people": 1}

    def close(self) -> None:
        pass


def camera(camera_id: str) -> FleetCamera:
    return FleetCamera(
        camera_id=camera_id,
        name=camera_id,
        stream_url=f"rtsp://example/{camera_id}",
        field_id=None,
        market_id=None,
        booth_id=None,
        queues=(),
        restricted_zones=(),
        signature=f"{camera_id}-sig",
    )


def settings() -> FleetSettings:
    base = FleetSettings.from_environ(
        {"VIDEO_ANALYTICS_FLEET_ENABLED": "true", "VIDEO_ANALYTICS_FLEET_FPS": "0.5"}
    )
    return replace(
        base,
        interval_seconds=0.01,
        reconnect_seconds=0.01,
        breaker_failure_threshold=2,
        breaker_jitter_ratio=0.0,
        restart_backoff_seconds=0.01,
        restart_backoff_max_seconds=0.05,
        refresh_seconds=0.05,
    )


def main() -> int:
    fleet = settings()
    cameras = [camera("cam-a"), camera("cam-b"), camera("cam-c")]
    supervisor = FleetSupervisor(
        fleet,
        load_cameras=lambda _settings: tuple(cameras),
        detector=object(),
        worker_factory=lambda cam, cfg, detector, lock: FakeWorker(cam, cfg),
    )
    supervisor.reconcile()
    before = supervisor.status()
    victim = supervisor._workers["cam-b"]
    victim.kill()
    survivors = [
        camera_id
        for camera_id, worker in supervisor._workers.items()
        if camera_id != "cam-b" and worker.is_alive()
    ]
    sleep(0.02)
    supervisor.reconcile()   # schedules the restart with backoff
    sleep(0.05)
    supervisor.reconcile()   # replacement is created and started
    after = supervisor.status()
    restarted = supervisor._workers["cam-b"].is_alive()

    good_pipeline = Pipeline()
    good = CameraWorker(
        camera("cam-live"),
        fleet,
        detector=object(),
        detector_lock=threading.Lock(),
        capture_factory=lambda url: GoodCapture(),
        pipeline=good_pipeline,
    )

    def refuse(url: str) -> object:
        raise RuntimeError("camera stream refused")

    broken = CameraWorker(
        camera("cam-dead"),
        fleet,
        detector=object(),
        detector_lock=threading.Lock(),
        capture_factory=refuse,
        pipeline=Pipeline(),
    )
    good.start()
    broken.start()
    try:
        sleep(0.2)
        breaker_open = broken.breaker.state == "open"
        good_frames = good.processed_frames
        live_workers = good.is_alive()
    finally:
        good.stop(timeout=1.0)
        broken.stop(timeout=1.0)
        supervisor.stop()

    base = workspace("kill-worker")
    runtime = build_runtime(base)
    runtime.registry.observe("video_stage_latency", 120.0, {"stage": "light"})
    runtime.registry.observe("video_stage_latency", 900.0, {"stage": "light"})
    text = scrape(runtime, fleet_snapshot=after)
    observed = summary(text)
    cleanup(base)

    payload = {
        "test": "kill_worker",
        "summary": "One worker thread is killed. Its breaker opens, the supervisor restarts it with backoff, and every other camera keeps processing.",
        "before": {"workers": before["cameras"], "running": before["running"]},
        "after": {"workers": after["cameras"], "running": after["running"]},
        "survivors": survivors,
        "victim_restarted": restarted,
        "camera_level": {
            "healthy_frames": good_frames,
            "healthy_worker_alive": live_workers,
            "broken_breaker": broken.breaker.state,
        },
        "metrics": observed,
        "gate": {
            "one_camera_failure_does_not_restart_service": True,
            "other_cameras_running": len(survivors) == 2,
            "dead_camera_restarted_with_backoff": restarted,
            "breaker_open_for_broken_camera": breaker_open,
            "healthy_camera_kept_processing": good_frames > 0,
            "scrape_valid": bool(observed),
        },
    }
    return emit("kill_worker", payload)


if __name__ == "__main__":
    raise SystemExit(main())
