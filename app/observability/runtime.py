"""Process-wide observability runtime for the analytics API.

Holds the GPU probe, the alert evaluator, the durable DLQ, the storage counters,
and one registry. Main mounts the router; the ``/metrics`` endpoint asks this
runtime to combine the stage renderers with the new families and the SLO state.
"""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.observability.dlq import DlqService, JsonlDlqStore
from app.observability.gpu import GpuProbe
from app.observability.prometheus import Sample, parse, validate
from app.observability.registry import MetricContractError, MetricsRegistry
from app.observability.slo import AlertEvaluator, default_rules
from app.storage.policy import StorageCounters, StoragePolicy

DEFAULT_DLQ_PATH = "output/dlq/dlq.jsonl"


def _queue_inputs(snapshots: Sequence[Any]) -> dict[str, float | None]:
    depth_ratio = 0.0
    oldest = 0.0
    enqueued = 0
    dropped = 0
    for snapshot in snapshots:
        max_depth = max(1, int(getattr(snapshot, "max_depth", 0)))
        depth_ratio = max(depth_ratio, float(getattr(snapshot, "depth", 0)) / max_depth)
        oldest = max(oldest, float(getattr(snapshot, "oldest_age_ms", 0.0)))
        enqueued += int(getattr(snapshot, "enqueued_total", 0))
        dropped += sum(dict(getattr(snapshot, "dropped_total", {}) or {}).values())
    return {
        "queue_depth_ratio": depth_ratio if snapshots else None,
        "queue_oldest_age_ms": oldest if snapshots else None,
        "drop_ratio": (dropped / enqueued) if enqueued else 0.0,
    }


def _fleet_inputs(fleet: Mapping[str, object] | None) -> dict[str, float | None]:
    if not fleet:
        return {}
    workers = list(fleet.get("workers") or [])
    if not workers:
        return {}
    open_breakers = sum(
        1 for worker in workers if (worker.get("circuit") or {}).get("state") == "open"
    )
    return {
        "camera_circuit_open_ratio": open_breakers / len(workers),
        "cameras_total": float(len(workers)),
        "cameras_running": float(
            sum(
                1
                for worker in workers
                if worker.get("status") in {"running", "connected", "starting"}
            )
        ),
    }


def _stage_p95(registry: MetricsRegistry, stage: str) -> float | None:
    labels = {"stage": stage}
    if not registry.latencies_seen("video_stage_latency", labels):
        return None
    return registry.percentiles("video_stage_latency", labels)["p95"]


class ObservabilityRuntime:
    """Owns the S8 surfaces. One instance per process."""

    def __init__(
        self,
        *,
        registry: MetricsRegistry | None = None,
        gpu_probe: GpuProbe | None = None,
        alert_evaluator: AlertEvaluator | None = None,
        dlq: DlqService | None = None,
        storage_policy: StoragePolicy | None = None,
        storage_counters: StorageCounters | None = None,
    ) -> None:
        self.registry = registry or MetricsRegistry()
        self._declare_known_latencies()
        self.gpu = gpu_probe or GpuProbe()
        self.alerts = alert_evaluator or AlertEvaluator(default_rules(os.environ))
        self.dlq = dlq or _build_dlq(self.registry)
        self.storage_policy = storage_policy or StoragePolicy.from_environ(os.environ)
        self.storage_counters = storage_counters or StorageCounters()
        self.started = monotonic()
        self._last_slo_values: dict[str, float | None] = {}
        self._lock = Lock()

    def _declare_known_latencies(self) -> None:
        for stage in ("light", "incident", "fruit", "sam", "ingest"):
            self.registry.declare_latency(
                "video_stage_latency",
                {"stage": stage},
                help_text="Wall time per stage request in milliseconds.",
            )

    # -- SLO inputs -------------------------------------------------------
    def slo_values(
        self,
        *,
        queue_snapshots: Sequence[Any] = (),
        fleet_snapshot: Mapping[str, object] | None = None,
        publisher_snapshot: Mapping[str, object] | None = None,
        extra: Mapping[str, float | None] | None = None,
    ) -> dict[str, float | None]:
        values: dict[str, float | None] = {
            "light_p95_ms": _stage_p95(self.registry, "light"),
            "incident_p95_ms": _stage_p95(self.registry, "incident"),
            "frame_age_p95_ms": _stage_p95(self.registry, "ingest"),
            "decode_error_ratio": self.registry.get("video_stage_decode_error_ratio"),
            "vram_ratio": None,
            "gpu_temperature_c": None,
            "queue_depth_ratio": None,
            "queue_oldest_age_ms": None,
            "drop_ratio": None,
            "outbox_age_seconds": None,
            "dlq_pending": float(self.dlq.store.summary()["pending"]),
        }
        values.update(_queue_inputs(queue_snapshots))
        values.update(_fleet_inputs(fleet_snapshot))
        if publisher_snapshot:
            values["outbox_age_seconds"] = float(
                publisher_snapshot.get("max_outbox_age_seconds") or 0.0
            )
        gpus = self.gpu.summary().get("gpus") or []
        if gpus:
            values["vram_ratio"] = max(float(item["vram_ratio"]) for item in gpus)
            values["gpu_temperature_c"] = max(float(item["temperature_c"]) for item in gpus)
        if extra:
            values.update(extra)
        with self._lock:
            self._last_slo_values = dict(values)
        return values

    def assess(self, **kwargs: Any) -> list[dict[str, object]]:
        return self.alerts.evaluate(self.slo_values(**kwargs))

    def last_slo_values(self) -> dict[str, float | None]:
        with self._lock:
            return dict(self._last_slo_values)

    # -- rendering --------------------------------------------------------
    def stage_metrics(
        self,
        *,
        queue_snapshots: Sequence[Any] = (),
        scheduler_metrics: Any = None,
        inference_metrics: Any = None,
        fleet_snapshot: Mapping[str, object] | None = None,
        publisher_snapshot: Mapping[str, object] | None = None,
        extra: Mapping[str, float | None] | None = None,
    ) -> str:
        """Full scrape: existing stage renderers plus S8 families."""

        self.assess(
            queue_snapshots=queue_snapshots,
            fleet_snapshot=fleet_snapshot,
            publisher_snapshot=publisher_snapshot,
            extra=extra,
        )
        parts: list[str] = []
        if scheduler_metrics is not None:
            parts.append(scheduler_metrics.render_prometheus())
        if inference_metrics is not None:
            render = getattr(inference_metrics, "render_prometheus", None)
            if callable(render):
                parts.append(render())
        parts.append(self.registry.render())
        parts.append(self.gpu.render_prometheus())
        parts.append(render_fleet(fleet_snapshot or {}))
        if publisher_snapshot is not None:
            from app.management.publisher import PUBLISHER_METRICS

            parts.append(PUBLISHER_METRICS.render_prometheus())
        parts.append(self.dlq.render_prometheus())
        parts.append(self.storage_counters.render_prometheus())
        parts.append(self.alerts.render_prometheus())
        parts.append(_runtime_info(self))
        return _join(parts)

    def status(
        self,
        *,
        queue_snapshots: Sequence[Any] = (),
        fleet_snapshot: Mapping[str, object] | None = None,
        publisher_snapshot: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        self.assess(
            queue_snapshots=queue_snapshots,
            fleet_snapshot=fleet_snapshot,
            publisher_snapshot=publisher_snapshot,
        )
        return {
            "uptime_seconds": round(monotonic() - self.started, 3),
            "profile": os.environ.get("VIDEO_ANALYTICS_PROFILE", "unknown"),
            "gpu": self.gpu.summary(),
            "alerts": self.alerts.summary(),
            "dlq": self.dlq.summary(),
            "storage": {
                "policy": {
                    "fruit": {
                        "store_processed_image": self.storage_policy.fruit_store_processed_image,
                        "store_prediction": self.storage_policy.fruit_store_prediction,
                        "store_skipped_frames": self.storage_policy.fruit_skipped_frames,
                    },
                    "human": {
                        "store_event_frames": self.storage_policy.human_store_event_frames,
                        "store_all_processed_frames": self.storage_policy.human_store_all_processed_frames,
                        "event_types": list(self.storage_policy.human_event_types),
                        "pre_event_seconds": self.storage_policy.pre_event_seconds,
                        "post_event_seconds": self.storage_policy.post_event_seconds,
                    },
                },
                "counters": self.storage_counters.snapshot(),
            },
            "slo_inputs": self.last_slo_values(),
            "metrics": self.registry.summary(),
        }


def _build_dlq(registry: MetricsRegistry) -> DlqService:
    raw = os.environ.get("VIDEO_ANALYTICS_DLQ_PATH") or DEFAULT_DLQ_PATH
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        store = JsonlDlqStore(
            path,
            max_records=int(os.environ.get("VIDEO_ANALYTICS_DLQ_MAX_RECORDS", "10000")),
            max_bytes=int(os.environ.get("VIDEO_ANALYTICS_DLQ_MAX_BYTES", str(16 * 1024 * 1024))),
        )
    except OSError:
        store = JsonlDlqStore("/tmp/video-analytics-dlq/dlq.jsonl")
    service = DlqService(store, registry=registry)
    return service


def render_fleet(fleet: Mapping[str, object]) -> str:
    workers = list(fleet.get("workers") or [])
    lines = [
        "# HELP video_fleet_enabled Whether the continuous fleet supervisor is on.",
        "# TYPE video_fleet_enabled gauge",
        f"video_fleet_enabled {1 if fleet.get('enabled') else 0}",
        "# HELP video_fleet_cameras Configured cameras in the fleet.",
        "# TYPE video_fleet_cameras gauge",
        f"video_fleet_cameras {len(workers)}",
        "# HELP video_fleet_running Cameras in a running state.",
        "# TYPE video_fleet_running gauge",
        f"video_fleet_running {fleet.get('running', 0)}",
        "# HELP video_camera_circuit_open Per-camera breaker state; 1 means open.",
        "# TYPE video_camera_circuit_open gauge",
        "# HELP video_camera_consecutive_failures Consecutive camera failures.",
        "# TYPE video_camera_consecutive_failures gauge",
        "# HELP video_camera_last_frame_age_seconds Age of the last processed frame.",
        "# TYPE video_camera_last_frame_age_seconds gauge",
        "# HELP video_camera_processed_frames_total Frames processed by this camera.",
        "# TYPE video_camera_processed_frames_total counter",
    ]
    for worker in workers:
        camera_id = str(worker.get("cameraId", "unknown"))
        circuit = worker.get("circuit") or {}
        label = f'{{camera_id="{camera_id}"}}'
        lines.append(
            f"video_camera_circuit_open{label} "
            f"{1 if circuit.get('state') == 'open' else 0}"
        )
        lines.append(
            f"video_camera_consecutive_failures{label} "
            f"{circuit.get('consecutive_failures', 0)}"
        )
        lines.append(
            f"video_camera_last_frame_age_seconds{label} "
            f"{worker.get('lastFrameAgeSeconds') or 0.0:.3f}"
        )
        lines.append(
            f"video_camera_processed_frames_total{label} "
            f"{worker.get('processedFrames', 0)}"
        )
    return "\n".join(lines) + "\n"


def _runtime_info(runtime: ObservabilityRuntime) -> str:
    return (
        "# HELP video_observability_uptime_seconds Time since the runtime started.\n"
        "# TYPE video_observability_uptime_seconds gauge\n"
        f"video_observability_uptime_seconds {round(monotonic() - runtime.started, 3)}\n"
    )


def _join(parts: Iterable[str]) -> str:
    text = "\n".join(part.rstrip("\n") for part in parts if part and part.strip()) + "\n"
    problems = validate(parse(text))
    if problems:
        raise MetricContractError(
            "metrics scrape contract violated: " + "; ".join(problems[:5])
        )
    return text


_RUNTIME: ObservabilityRuntime | None = None
_RUNTIME_LOCK = Lock()


def runtime() -> ObservabilityRuntime:
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = ObservabilityRuntime()
        return _RUNTIME


def set_runtime(value: ObservabilityRuntime | None) -> None:
    """Test and script hook; production uses the lazy singleton."""

    global _RUNTIME
    with _RUNTIME_LOCK:
        _RUNTIME = value


def slo_values_from_samples(samples: Sequence[Sample]) -> dict[str, float | None]:
    """Small helper for scripts that read a scrape instead of the live runtime."""

    values: dict[str, float | None] = {}
    for sample in samples:
        if sample.name == "video_stage_latency_p95_ms":
            stage = sample.labels.get("stage")
            if stage in {"light", "incident", "ingest"}:
                key = "frame_age_p95_ms" if stage == "ingest" else f"{stage}_p95_ms"
                values[key] = sample.value
    return values
