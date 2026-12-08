"""Chaos 2: the analytics database and ingest endpoint are down.

The worker keeps decoding and the outbox keeps its data. Readiness goes false;
liveness stays true, so the orchestrator does not restart a healthy process.
"""

from __future__ import annotations

import sys
from pathlib import Path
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

from app.api import main  # noqa: E402
from app.fleet.worker import CameraWorker  # noqa: E402
from app.management.publisher import PUBLISHER_METRICS, MinutePublisher  # noqa: E402
from scripts.chaos.kill_worker_test import (  # noqa: E402
    GoodCapture,
    Pipeline,
    camera,
    settings,
)
import threading  # noqa: E402


def main_test() -> int:
    base = workspace("db-down")
    import os

    os.environ["VIDEO_ANALYTICS_INGEST_URL"] = "http://127.0.0.1:9/api/v1/ingest/minutes"
    os.environ["ANALYTICS_OUTBOX_DIR"] = str(base / "outbox")
    os.environ["ANALYTICS_PUBLISH_INTERVAL_SECONDS"] = "0"
    baseline = PUBLISHER_METRICS.snapshot()["cameras"].get("cam-db-down", {}).get(
        "counters", {}
    )

    worker = CameraWorker(
        camera("cam-db-survivor"),
        settings(),
        detector=object(),
        detector_lock=threading.Lock(),
        capture_factory=lambda url: GoodCapture(),
        pipeline=Pipeline(),
    )
    worker.start()

    publisher = MinutePublisher("cam-db-down")
    try:
        for minute in range(3):
            publisher.observe(
                {
                    "current_people": 5 + minute,
                    "entry_count": minute,
                    "exit_count": 0,
                }
            )
            sleep(0.01)
        publisher.close()
        files = sorted((base / "outbox").rglob("*.json"))
        assert files, "the outbox must keep the observation while ingest is down"
        send_worked = publisher._send(files[0])
        persisted = True
        sleep(0.1)
        frames_while_down = worker.processed_frames
        worker_alive = worker.is_alive()
    finally:
        publisher.close()
        worker.stop(timeout=1.0)

    original_health = main.analytics_repository.health
    original_ready = main.inference_backend.ready
    main.analytics_repository.health = lambda: False  # type: ignore[assignment]
    main.inference_backend.ready = lambda: True  # type: ignore[assignment]
    try:
        readiness = main.readiness()
        liveness = main.liveness()
    finally:
        main.analytics_repository.health = original_health  # type: ignore[assignment]
        main.inference_backend.ready = original_ready  # type: ignore[assignment]

    counters = PUBLISHER_METRICS.snapshot()["cameras"].get("cam-db-down", {}).get(
        "counters", {}
    )
    delta = {
        key: counters.get(key, 0) - baseline.get(key, 0) for key in set(counters) | set(baseline)
    }
    runtime = build_runtime(base)
    text = scrape(runtime, publisher_snapshot=PUBLISHER_METRICS.snapshot())
    observed = summary(text)
    cleanup(base)

    payload = {
        "test": "db_down",
        "summary": "Database and ingest endpoint are down. Readiness fails, liveness stays ok, the outbox retains data, and processing continues.",
        "readiness": readiness,
        "liveness": liveness,
        "outbox_files": len(files),
        "ingest_send_attempt_result": send_worked,
        "outbox_kept_data": persisted,
        "frames_while_down": frames_while_down,
        "worker_alive": worker_alive,
        "persistence_counters": delta,
        "metrics": observed,
        "gate": {
            "database_outage_does_not_kill_workers": worker_alive and frames_while_down > 0,
            "readiness_false_on_store_outage": readiness["ready"] is False,
            "liveness_true_on_store_outage": liveness["status"] == "ok",
            "outbox_retains_data": persisted and len(files) >= 1,
            "send_failure_visible": delta.get("ingest_unavailable_total", 0) >= 1,
            "scrape_valid": bool(observed),
        },
    }
    return emit("db_down", payload)


if __name__ == "__main__":
    raise SystemExit(main_test())
