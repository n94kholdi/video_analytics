"""Fruit stage execution, timeout/stale recovery, and the platform finisher.

The worker owns everything the web process used to do synchronously:

- the SAM count stage and the VLM quality stage, in that order;
- one processed image plus one prediction per stage, never a skipped frame;
- a bounded attempt count, so a poison job ends in DLQ instead of a loop;
- a heartbeat per stage, so a dead worker is detected by the watchdog and not by
  a request timeout;
- the final fact handoff, so Prisma stays owned by the platform.

Nothing here blocks a web request. A failure returns a failed outcome; it never
raises into the dispatcher loop and never stops the next camera.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Protocol, runtime_checkable
from uuid import uuid4

from app.fruit.model import (
    FruitMetrics,
    FruitProfile,
    FruitRun,
    FruitRunOutcome,
    FruitStage,
    ProcessedArtifact,
    RunStatus,
    StagePrediction,
    StageRecord,
    StageStatus,
)
from app.fruit.settings import FruitSettings
from app.fruit.store import ArtifactStore, StageStore

logger = logging.getLogger(__name__)

Clock = Callable[[], float]


class StageTimeout(RuntimeError):
    """The stage exceeded its deadline. Retried once, then dead-lettered."""


class FinisherError(RuntimeError):
    """The platform rejected or lost the final fact."""


@dataclass(frozen=True, slots=True)
class StageRequest:
    profile: FruitProfile
    run: FruitRun
    stage: FruitStage
    now: float
    context: Mapping[str, Any] | None = None


@runtime_checkable
class StageClient(Protocol):
    def run(self, request: StageRequest) -> StagePrediction: ...


@dataclass(frozen=True, slots=True)
class StageOutcome:
    """Result of one stage attempt, always returned, never raised."""

    run_id: str
    stage: FruitStage
    ok: bool
    retryable: bool
    prediction: Mapping[str, Any] | None = None
    artifact_ref: str | None = None
    error: str | None = None


@runtime_checkable
class RunFinisher(Protocol):
    def finish(self, outcome: FruitRunOutcome) -> None: ...


class RecordingFinisher:
    """Test/load twin: records what would be written to the platform."""

    def __init__(self) -> None:
        self.outcomes: list[FruitRunOutcome] = []
        self._lock = threading.RLock()

    def finish(self, outcome: FruitRunOutcome) -> None:
        with self._lock:
            self.outcomes.append(outcome)

    def by_run(self, run_id: str) -> list[FruitRunOutcome]:
        return [item for item in self.outcomes if item.run_id == run_id]


@dataclass
class PlatformRunFinisher:
    """Thin call into the platform; the platform owns the Prisma rows."""

    base_url: str
    secret: str = ""
    timeout_seconds: float = 30.0

    def finish(self, outcome: FruitRunOutcome) -> None:
        payload = {
            "status": outcome.status.value,
            "startedAt": _iso(outcome.started_at),
            "finishedAt": _iso(outcome.finished_at),
            "count": dict(outcome.count) if outcome.count else None,
            "quality": dict(outcome.quality) if outcome.quality else None,
            "countArtifactRef": outcome.count_artifact_ref,
            "qualityArtifactRef": outcome.quality_artifact_ref,
            "error": outcome.error,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/internal/fruit-sampling/runs/{outcome.run_id}/finish",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"x-sampling-secret": self.secret} if self.secret else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                if response.status >= 300:
                    raise FinisherError(f"platform returned {response.status}")
        except urllib.error.HTTPError as exc:
            raise FinisherError(f"platform rejected outcome: {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise FinisherError(f"platform unreachable: {exc.reason}") from exc


# ---------------------------------------------------------------------------
# HTTP stage clients (SAM count, VLM quality)
# ---------------------------------------------------------------------------

Transport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


def _urlopen_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        return exc.code, exc.read()


def _multipart(field: str, filename: str, content: bytes, extra: Mapping[str, str]) -> tuple[bytes, str]:
    boundary = f"----fruit{uuid4().hex}"
    parts: list[bytes] = []
    for key, value in extra.items():
        parts.append(
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n"
                f"{value}\r\n"
            ).encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\";"
            f" filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


@dataclass
class HttpFruitStages:
    """SAM count and VLM quality over the existing fruit-pipeline/video-analytics API.

    This is the logic the Next.js runner used to own: capture, SAM job, poll,
    pallet crop, quality verdict, merge. It runs in the backend process so a
    web request never waits for a model.
    """

    sam_base_url: str
    analytics_base_url: str
    timeout_seconds: float = 300.0
    poll_interval_seconds: float = 1.5
    transport: Transport = _urlopen_transport
    auth_headers: Mapping[str, str] | None = None
    clock: Clock = time.time

    # -- public ------------------------------------------------------------

    def run(self, request: StageRequest) -> StagePrediction:
        if request.stage is FruitStage.COUNT:
            return self._count(request)
        return self._quality(request)

    # -- stages ------------------------------------------------------------

    def prepare(self, request: StageRequest) -> Mapping[str, Any]:
        """Create the SAM job (and its pallet crop) before either stage runs.

        ``fruit-pipeline`` writes ``pallet_crop.png`` synchronously inside job
        creation, so the quality stage can score that crop while SAM counts.
        """

        job_id, job = self._create_job(request)
        return {
            "service_job_id": job_id,
            "crop_box": job.get("crop_box") or [],
            "_parallel": True,
            "_skip_artifact": True,
        }

    def _create_job(self, request: StageRequest) -> tuple[str, Mapping[str, Any]]:
        profile = request.profile
        input_row = self._json(
            "POST",
            f"{self.sam_base_url}/api/v1/stream-inputs",
            {"camera_id": profile.camera_id, "stream_url": profile.stream_url},
        )
        input_id = str(input_row["id"])
        width = float(input_row.get("width") or 0)
        height = float(input_row.get("height") or 0)
        corners = [
            {
                "x": min(width, max(0.0, x * width)),
                "y": min(height, max(0.0, y * height)),
            }
            for x, y in profile.corners
        ]
        job = self._json(
            "POST",
            f"{self.sam_base_url}/api/v1/jobs",
            {
                "input_id": input_id,
                "camera_id": profile.camera_id,
                "corners": corners,
                "pallet_type": profile.pallet_type,
                "processing_mode": "interval",
                "inference_mode": "sam_only",
                "use_captured_frame": True,
                "crop_to_pallet": True,
                "save_detection_crops": False,
                "resize_to_calibration": True,
                "allow_unsafe_resize": False,
            },
        )
        job_id = str(job["id"])
        if job.get("input_id") != input_id or job.get("camera_id") != profile.camera_id:
            raise ValueError("captured frame does not match camera")
        return job_id, job

    def _count(self, request: StageRequest) -> StagePrediction:
        context = dict(request.context or {})
        job_id = str(context.get("service_job_id") or "")
        if not job_id:
            job_id, _job = self._create_job(request)
        completed = self._wait(job_id, request.now)
        result = completed.get("result") or {}
        frames = result.get("frames") or []
        last = frames[-1] if frames else {}
        image = self._bytes(
            "GET", f"{self.sam_base_url}/api/v1/jobs/{job_id}/artifacts/pallet_crop.png"
        )
        payload = {
            "fruit_count": last.get("num_fruits"),
            "processed_frames": result.get("processed_frame_count", len(frames)),
            "total_observations": result.get("total_fruit_observations", 0),
            "measurement_mode": result.get("measurement_mode"),
            "size_statistics": _size_statistics(frames),
            "preview_url": result.get("preview_url"),
            "crop_box": context.get("crop_box") or completed.get("crop_box") or [],
            "service_job_id": job_id,
            # Geometry for the quality merge: distribute the ROI verdict across
            # the fruits SAM found. No pixels, only boxes and scores.
            "frames": frames,
        }
        return StagePrediction(payload=payload, image=image)

    def _quality(self, request: StageRequest) -> StagePrediction:
        context = dict(request.context or {})
        job_id = str(context.get("service_job_id") or "")
        if not job_id:
            return StagePrediction(payload={}, error="count stage produced no job id")
        image = context.get("_image")
        if not isinstance(image, bytes) or not image:
            image = self._bytes(
                "GET",
                f"{self.sam_base_url}/api/v1/jobs/{job_id}/artifacts/pallet_crop.png",
            )
        body, content_type = _multipart(
            "media", "pallet-crop.png", image, {"num_frames": "1"}
        )
        verdict = self._json(
            "POST",
            f"{self.analytics_base_url}/api/v1/fruit-quality",
            body,
            content_type=content_type,
        )
        verdict_with_box = {**verdict, "roi_crop_box": context.get("crop_box") or []}
        if context.get("_parallel"):
            # count may still be running; the dispatcher merges at finish.
            return StagePrediction(payload=verdict_with_box, image=image)
        merged = self._json(
            "POST",
            f"{self.analytics_base_url}/api/v1/fruit-quality/merge",
            {
                "quality": verdict_with_box,
                "counting_result": {
                    "fruit_count": context.get("fruit_count"),
                    "processed_frames": context.get("processed_frames"),
                    "frames": context.get("frames") or [],
                },
            },
        )
        return StagePrediction(payload=merged, image=image)

    # -- transport helpers -------------------------------------------------

    def _wait(self, job_id: str, now: float) -> Mapping[str, Any]:
        deadline = now + self.timeout_seconds
        url = f"{self.sam_base_url}/api/v1/jobs/{job_id}"
        while True:
            job = self._json("GET", url, None)
            status = job.get("status")
            if status == "completed" and job.get("result"):
                return job
            if status in {"failed", "cancelled"}:
                raise ValueError(str(job.get("error") or "fruit counting failed"))
            if self.clock() >= deadline:
                raise StageTimeout(f"fruit job {job_id} exceeded {self.timeout_seconds:.0f}s")
            time.sleep(self.poll_interval_seconds)

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers = dict(self.auth_headers or {})
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def _json(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        *,
        content_type: str = "application/json",
    ) -> Mapping[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        status, raw = self.transport(
            method, url, self._headers(content_type if body is not None else None), body, self.timeout_seconds
        )
        if status >= 300:
            raise ValueError(f"{url} returned {status}")
        document = json.loads(raw or b"{}")
        data = document.get("data") if isinstance(document, dict) else None
        if data is None:
            raise ValueError(f"{url} returned no data")
        return data

    def _bytes(self, method: str, url: str) -> bytes:
        status, raw = self.transport(method, url, self._headers(), None, self.timeout_seconds)
        if status >= 300:
            raise ValueError(f"{url} returned {status}")
        return raw


def _clean(values: list[Any]) -> list[float]:
    return [
        float(value)
        for value in values
        if isinstance(value, (int, float)) and value > 0
    ]


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        position - lower
    )


def _summarize(values: list[float]) -> Mapping[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    total = sum(ordered)
    return {
        "count": len(ordered),
        "mean": round(total / len(ordered), 2),
        "median": round(_percentile(ordered, 0.5), 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
        "p10": round(_percentile(ordered, 0.1), 2),
        "p90": round(_percentile(ordered, 0.9), 2),
    }


def _build_histogram(values: list[float]) -> list[Mapping[str, Any]]:
    buckets: list[Mapping[str, Any]] = []
    for start in range(0, 220, 2):
        end = start + 2
        count = sum(1 for value in values if start <= value < end)
        if count:
            buckets.append({"from_mm": start, "to_mm": end, "count": count})
    overflow = sum(1 for value in values if value >= 220)
    if overflow:
        buckets.append({"from_mm": 220, "to_mm": 222, "count": overflow})
    return buckets


def _size_statistics(frames: Any) -> Mapping[str, Any] | None:
    """Port of ``runSizeStatistics`` (stats.ts): pooled per-fruit sizes only."""

    if not isinstance(frames, list) or not frames:
        return None
    fruits = [
        fruit
        for frame in frames
        if isinstance(frame, dict)
        for fruit in (frame.get("fruits") or [])
        if isinstance(fruit, dict)
    ]
    widths = _clean([(fruit.get("size") or {}).get("width_mm") for fruit in fruits])
    lengths = _clean([(fruit.get("size") or {}).get("length_mm") for fruit in fruits])
    diameters = _clean(
        [(fruit.get("size") or {}).get("equivalent_diameter_mm") for fruit in fruits]
    )
    if not diameters:
        return None
    return {
        "count": len(diameters),
        "diameter_mm": _summarize(diameters),
        "width_mm": _summarize(widths),
        "length_mm": _summarize(lengths),
        "histogram": _build_histogram(diameters),
    }


def _iso(value: float) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(value, timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


@dataclass
class FruitRunExecutor:
    """Runs one stage with bounded attempts. Never raises past ``execute``."""

    sam: StageClient
    quality: StageClient
    artifacts: ArtifactStore
    stages: StageStore
    finisher: RunFinisher
    settings: FruitSettings
    metrics: FruitMetrics
    clock: Clock = time.time

    def prepare(self, request: StageRequest) -> Mapping[str, Any] | None:
        """Let the SAM client create the job and crop before the stages run."""

        prepare = getattr(self.sam, "prepare", None)
        if not callable(prepare):
            return None
        return prepare(request)

    def execute(self, request: StageRequest) -> StageOutcome:
        run = request.run
        stage = request.stage
        now = self.clock()
        existing = self.stages.get(run.run_id, stage)
        attempt = (existing.attempt if existing else 0) + 1
        if attempt > self.settings.max_attempts:
            error = f"{stage.value} exceeded {self.settings.max_attempts} attempts"
            self.stages.finish(
                run.run_id, stage, StageStatus.FAILED, now, error=error
            )
            self.metrics.count_stage(stage, "failed")
            return StageOutcome(
                run_id=run.run_id,
                stage=stage,
                ok=False,
                retryable=False,
                error=error,
            )

        self.stages.start(run.run_id, stage, now, attempt)
        self.metrics.count_stage(stage, "started")
        try:
            client = self.sam if stage is FruitStage.COUNT else self.quality
            prediction = client.run(request)
            if not prediction.ok:
                raise ValueError(prediction.error or f"{stage.value} returned no prediction")
            if prediction.image is None:
                # A skipped frame has no processed image and is never stored.
                self.artifacts.note_skipped(run.run_id, stage, "no_processed_frame")
                self.metrics.skipped_frames += 1
                raise ValueError("no processed frame produced")
            context = request.context or {}
            reuse_ref = (
                context.get("_count_artifact_ref")
                if stage is FruitStage.QUALITY
                else None
            )
            if reuse_ref:
                # Quality reads the same processed pallet frame the count stage
                # stored: one image per run, not one per stage.
                artifact_ref = str(reuse_ref)
            elif context.get("_skip_artifact"):
                # Parallel quality scores the same prepared crop the count
                # stage stores; it must not write a second image.
                artifact_ref = None
            else:
                artifact_ref = self.artifacts.save(
                    ProcessedArtifact(
                        run_id=run.run_id,
                        stage=stage,
                        image=prediction.image,
                        prediction=prediction.payload,
                    )
                )
                self.metrics.artifacts_saved += 1
            self.stages.finish(
                run.run_id,
                stage,
                StageStatus.SUCCEEDED,
                self.clock(),
                prediction=prediction.payload,
                artifact_ref=artifact_ref,
            )
            self.metrics.count_stage(stage, "succeeded")
            return StageOutcome(
                run_id=run.run_id,
                stage=stage,
                ok=True,
                retryable=False,
                prediction=prediction.payload,
                artifact_ref=artifact_ref,
            )
        except StageTimeout as exc:
            self.metrics.timed_out += 1
            return self._fail(run, stage, exc, retryable=attempt < self.settings.max_attempts, timeout=True)
        except Exception as exc:  # noqa: BLE001 - one job must not stop others
            return self._fail(run, stage, exc, retryable=attempt < self.settings.max_attempts)

    def _fail(
        self,
        run: FruitRun,
        stage: FruitStage,
        exc: BaseException,
        *,
        retryable: bool,
        timeout: bool = False,
    ) -> StageOutcome:
        message = str(exc) or exc.__class__.__name__
        status = StageStatus.TIMEOUT if timeout else StageStatus.FAILED
        closed = self.stages.finish(
            run.run_id, stage, status, self.clock(), error=message[:1000]
        )
        self.metrics.count_stage(stage, status.value)
        logger.warning("fruit stage failed run=%s stage=%s error=%s", run.run_id, stage.value, message)
        return StageOutcome(
            run_id=run.run_id,
            stage=stage,
            ok=False,
            retryable=retryable and closed,
            error=message,
        )

    # -- final fact --------------------------------------------------------

    def complete(
        self,
        run: FruitRun,
        *,
        count: Mapping[str, Any] | None,
        quality: Mapping[str, Any] | None,
        count_ref: str | None,
        quality_ref: str | None,
        error: str | None = None,
    ) -> None:
        """Hand the final fact to the platform and update profile health."""

        now = self.clock()
        outcome = FruitRunOutcome(
            run_id=run.run_id,
            camera_id=run.camera_id,
            status=RunStatus.FAILED if error and count is None else RunStatus.SUCCEEDED,
            started_at=run.started_at or now,
            finished_at=now,
            count=count,
            quality=quality,
            count_artifact_ref=count_ref,
            quality_artifact_ref=quality_ref,
            error=error,
        )
        try:
            self.finisher.finish(outcome)
        except Exception as exc:  # noqa: BLE001 - the platform may be down
            logger.error("fruit finisher failed run=%s error=%s", run.run_id, exc)
            raise
        if outcome.status is RunStatus.FAILED:
            self.metrics.failed += 1
        else:
            self.metrics.completed += 1


# ---------------------------------------------------------------------------
# Stale recovery (watchdog, not a web timeout)
# ---------------------------------------------------------------------------


@dataclass
class FruitStaleRecovery:
    """Fails stages whose heartbeat stopped. Independent of Next.js and of HTTP."""

    source: Any
    stages: StageStore
    executor: FruitRunExecutor
    settings: FruitSettings
    metrics: FruitMetrics
    clock: Clock = time.time

    def sweep(self, now: float | None = None) -> list[StageRecord]:
        moment = self.clock() if now is None else now
        recovered: list[StageRecord] = []
        for record in self.stages.stale(moment, self.settings.stale_after_seconds):
            message = (
                f"{record.stage.value} stage heartbeat expired after "
                f"{self.settings.stale_after_seconds:.0f}s"
            )
            if not self.stages.finish(
                record.run_id, record.stage, StageStatus.FAILED, moment, error=message
            ):
                continue
            self.source.mark_run_failed(record.run_id, message, moment)
            self.metrics.stale_recovered += 1
            self.metrics.count_stage(record.stage, "stale")
            recovered.append(record)
            logger.warning("recovered stale fruit stage run=%s stage=%s", record.run_id, record.stage.value)
        return recovered
