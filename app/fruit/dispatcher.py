"""Fruit dispatcher: claim, admit, enqueue, consume, and finish.

One flow, in order:

1. ``claim_due`` claims the next enabled profiles from the database and creates a
   ``RUNNING`` run row. The profile's ``nextDueAt`` advances from now with
   per-camera phase plus jitter, so a missed window is never replayed.
2. Manual ``QUEUED`` runs are claimed with a reserved slot and a per-minute cap,
   so a user cannot starve the scheduled fleet and the fleet cannot starve users.
3. Each claimed run is admitted to ``q.sam.fruit`` with a per-camera dedupe key.
   A full queue rejects with a counted reason; nothing is buffered.
4. Consumers dequeue ``q.sam.fruit`` and then ``q.vlm.fruit``. One stage per
   item, one item per run step; on success the quality stage is enqueued, on
   failure the queue retries and then dead-letters.
5. The final fact is handed to the platform finisher (Prisma owner). The worker
   never writes the run row itself.

The central scheduler from S3 drives only the sweep. It runs in this process,
never in Next.js, and a lease guarantees one sweep across replicas.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Any, Callable, Mapping
from uuid import uuid4

from app.contracts.base import SCHEMA_VERSION, MessageMeta, ModelDescriptor, Priority
from app.contracts.roi import roi_from_pallet_corners
from app.contracts.schemas import FrameEnvelope, InferenceRequest, QueueEnvelope
from app.fruit.cadence import FruitCadence
from app.fruit.model import (
    ClaimedRun,
    FruitMetrics,
    FruitProfile,
    FruitRun,
    FruitStage,
    RunStatus,
    StageStatus,
)
from app.fruit.settings import FruitSettings
from app.fruit.source import FruitSource, InMemoryFruitSource, SqlFruitSource
from app.fruit.store import (
    ArtifactStore,
    InMemoryArtifactStore,
    InMemoryStageStore,
    ProcessedFrameStore,
    SqlStageStore,
    StageStore,
)
from app.fruit.worker import (
    FruitRunExecutor,
    FruitStaleRecovery,
    HttpFruitStages,
    PlatformRunFinisher,
    RecordingFinisher,
    RunFinisher,
    StageClient,
    StageRequest,
)
from app.queue.broker import EnqueuedItem, QueueBroker
from app.queue.memory import InMemoryBroker
from app.scheduler import Scheduler
from app.scheduler.lease import Job

logger = logging.getLogger(__name__)

Clock = Callable[[], float]

COUNT_QUEUE = "q.sam.fruit"
QUALITY_QUEUE = "q.vlm.fruit"


@dataclass(frozen=True, slots=True)
class SweepReport:
    now: float
    due: int = 0
    enqueued: int = 0
    duplicate: int = 0
    refused: int = 0
    manual: int = 0
    inflight: int = 0
    stale: int = 0
    sam_depth: int = 0
    quality_depth: int = 0


@dataclass
class FruitDispatcher:
    source: FruitSource
    broker: QueueBroker
    executor: FruitRunExecutor
    stages: StageStore
    settings: FruitSettings
    metrics: FruitMetrics
    cadence: FruitCadence
    clock: Clock = time.time
    _inflight: dict[str, ClaimedRun] = field(default_factory=dict)
    _manual_window: deque[float] = field(default_factory=deque)
    _lock: threading.RLock = field(default_factory=threading.RLock)
    # Parallel mode: prepared job context per run, per-stage outcomes, and the
    # set of runs that already wrote a final fact.
    _prepared: dict[str, dict[str, Any]] = field(default_factory=dict)
    _parallel_state: dict[str, dict[str, Any]] = field(default_factory=dict)
    _finished: set[str] = field(default_factory=set)

    # -- sweep -------------------------------------------------------------

    def sweep(self, now: float | None = None) -> SweepReport:
        moment = self.clock() if now is None else now
        stale = FruitStaleRecovery(
            source=self.source,
            stages=self.stages,
            executor=self.executor,
            settings=self.settings,
            metrics=self.metrics,
            clock=self.clock,
        ).sweep(moment)

        # Manual runs are claimed first and keep a reserved claim slot in every
        # sweep, so scheduled work cannot fill the batch before a user's run.
        manual_claimed = self._claim_manual(moment)
        scheduled_limit = max(1, self.settings.max_claims_per_tick - len(manual_claimed))
        due = self.source.claim_due(moment, scheduled_limit)
        self.metrics.due += len(due)

        enqueued = duplicate = refused = 0
        for claimed in due:
            result = self._enqueue(claimed, FruitStage.COUNT, moment)
            if result == "accepted":
                enqueued += 1
                self.metrics.claimed += 1
            elif result == "duplicate":
                duplicate += 1
                self.metrics.duplicate += 1
                self._fail_unsent(claimed, "previous fruit run still in flight", moment)
            else:
                refused += 1
                self.metrics.dropped += 1
                self._fail_unsent(claimed, "fruit queue full or expired", moment)

        for claimed in manual_claimed:
            result = self._enqueue(claimed, FruitStage.COUNT, moment)
            if result == "accepted":
                enqueued += 1
                self.metrics.manual_claimed += 1
                self.metrics.claimed += 1
            elif result == "duplicate":
                duplicate += 1
                self._fail_unsent(claimed, "previous fruit run still in flight", moment)
            else:
                refused += 1
                self._fail_unsent(claimed, "fruit queue full or expired", moment)

        return SweepReport(
            now=moment,
            due=len(due),
            enqueued=enqueued,
            duplicate=duplicate,
            refused=refused,
            manual=len(manual_claimed),
            inflight=len(self._inflight),
            stale=len(stale),
            sam_depth=self.broker.depth(COUNT_QUEUE),
            quality_depth=self.broker.depth(QUALITY_QUEUE),
        )

    def _scheduled_inflight(self) -> int:
        return sum(
            1 for claimed in self._inflight.values() if claimed.run.trigger.value == "SCHEDULED"
        )

    def _claim_manual(self, now: float) -> list[ClaimedRun]:
        with self._lock:
            while self._manual_window and self._manual_window[0] < now - 60.0:
                self._manual_window.popleft()
            capacity = self.settings.manual_reserved_slots - self._manual_inflight()
            budget = self.settings.manual_jobs_per_minute - len(self._manual_window)
        if capacity <= 0 or budget <= 0:
            if budget <= 0:
                self.metrics.manual_rejected += 1
            return []
        claimed = self.source.claim_manual(now, min(capacity, budget))
        with self._lock:
            for _ in claimed:
                self._manual_window.append(now)
        return claimed

    def _manual_inflight(self) -> int:
        return sum(
            1 for claimed in self._inflight.values() if claimed.run.trigger.value == "MANUAL"
        )

    # -- admission ---------------------------------------------------------

    def _enqueue(self, claimed: ClaimedRun, stage: FruitStage, now: float) -> str:
        envelope = build_stage_envelope(
            claimed, stage, self.settings, self.broker, now
        )
        result = self.broker.enqueue(envelope)
        if result.accepted:
            with self._lock:
                self._inflight[claimed.run.run_id] = claimed
            return "accepted"
        return "duplicate" if result.reason == "duplicate" else "refused"

    def _fail_unsent(self, claimed: ClaimedRun, reason: str, now: float) -> None:
        self.source.mark_run_failed(claimed.run.run_id, reason, now)
        self.source.mark_profile_failure(claimed.profile.camera_id, reason, now)
        self.metrics.failed += 1

    # -- consumers ---------------------------------------------------------

    def consume(self, max_items: int = 1, timeout: float = 0.0) -> int:
        handled = 0
        for _ in range(max(0, max_items)):
            item = self.broker.dequeue((COUNT_QUEUE, QUALITY_QUEUE), timeout=timeout)
            if item is None:
                break
            try:
                self._handle(item)
            except Exception as exc:  # noqa: BLE001 - one item must not stop others
                logger.exception("fruit consumer failed on %s", item.envelope.meta.message_id)
                self.broker.nack(item, reason=f"consumer_error:{exc}")
                self.metrics.failed += 1
            handled += 1
        return handled

    def _handle(self, item: EnqueuedItem) -> None:
        envelope = item.envelope
        stage = FruitStage.COUNT if item.queue == COUNT_QUEUE else FruitStage.QUALITY
        run_id = envelope.meta.trace_id
        now = self.clock()
        with self._lock:
            claimed = self._inflight.get(run_id)
            already_finished = run_id in self._finished
        if already_finished:
            # The other stage already wrote the final fact; drop the late item.
            self.broker.ack(item)
            return
        if claimed is None:
            self.broker.nack(item, reason="unknown_run")
            return
        profile = claimed.profile
        expects_quality = bool(
            claimed.run.quality_requested and profile.quality_enabled
        )
        context: dict[str, Any] = {}

        if stage is FruitStage.QUALITY:
            if self.settings.parallel_stages:
                with self._lock:
                    state = dict(self._parallel_state.get(run_id) or {})
                    context = dict(self._prepared.pop(run_id, {}) or {})
                if state.get("quality_mode") == "sequential":
                    # Prepare was unavailable: quality waited for count success.
                    count_record = self.stages.get(run_id, FruitStage.COUNT)
                    if (
                        count_record is None
                        or count_record.status is not StageStatus.SUCCEEDED
                    ):
                        self.broker.nack(item, reason="count_stage_incomplete")
                        return
                    context = dict(count_record.prediction or {})
                    context["_count_artifact_ref"] = count_record.artifact_ref
                    context.setdefault(
                        "_image", _load_artifact(count_record.artifact_ref)
                    )
                elif not context.get("service_job_id"):
                    self.broker.nack(item, reason="quality_prepare_missing")
                    self._parallel_stage_done(
                        claimed,
                        stage,
                        None,
                        now,
                        "quality stage had no prepared job",
                    )
                    return
            else:
                count_record = self.stages.get(run_id, FruitStage.COUNT)
                if count_record is None or count_record.status is not StageStatus.SUCCEEDED:
                    self.broker.nack(item, reason="count_stage_incomplete")
                    return
                context = dict(count_record.prediction or {})
                context["_count_artifact_ref"] = count_record.artifact_ref
                # The processed frame already exists; quality must not store one more.
                context.setdefault("_image", _load_artifact(count_record.artifact_ref))
        elif self.settings.parallel_stages:
            with self._lock:
                self._parallel_state[run_id] = {
                    "count": None,
                    "quality": None,
                    "quality_expected": expects_quality,
                    "quality_enqueued": False,
                    "quality_mode": "sequential" if expects_quality else None,
                }
            if expects_quality:
                prepared = self._prepare(claimed, now)
                if prepared is not None:
                    with self._lock:
                        self._prepared[run_id] = dict(prepared)
                        self._parallel_state[run_id]["quality_mode"] = "parallel"
                    context.update(prepared)
                    # Quality skips the second artifact; count stores the one image.
                    context.pop("_skip_artifact", None)
                    admitted = self._enqueue(claimed, FruitStage.QUALITY, now)
                    with self._lock:
                        state = self._parallel_state[run_id]
                        if admitted == "accepted":
                            state["quality_enqueued"] = True
                        else:
                            self._prepared.pop(run_id, None)
                            state["quality_expected"] = False

        self.metrics.started += 1
        outcome = self.executor.execute(
            StageRequest(
                profile=profile,
                run=claimed.run,
                stage=stage,
                now=now,
                context=context,
            )
        )

        if outcome.ok:
            self.broker.ack(item)
        else:
            message = outcome.error or f"{stage.value} failed"
            if outcome.retryable:
                self.broker.nack(item, reason=f"{stage.value}_retry:{message}")
                self.metrics.count_stage(stage, "retry")
                return
            self.broker.nack(item, reason=f"{stage.value}_failed:{message}")

        if self.settings.parallel_stages:
            if stage is FruitStage.COUNT:
                with self._lock:
                    state = self._parallel_state.get(run_id)
                if state is not None and state.get("quality_mode") == "sequential":
                    if outcome.ok and state.get("quality_expected") and not state.get(
                        "quality_enqueued"
                    ):
                        admitted = self._enqueue(claimed, FruitStage.QUALITY, now)
                        with self._lock:
                            state = self._parallel_state.get(run_id)
                            if state is not None:
                                if admitted == "accepted":
                                    state["quality_enqueued"] = True
                                else:
                                    state["quality_expected"] = False
                                    state["quality"] = {
                                        "ok": False,
                                        "error": "quality stage not admitted",
                                    }
                    elif not outcome.ok:
                        with self._lock:
                            state = self._parallel_state.get(run_id)
                            if state is not None:
                                state["quality_expected"] = False
            self._parallel_stage_done(
                claimed,
                stage,
                outcome,
                now,
                None if outcome.ok else (outcome.error or f"{stage.value} failed"),
            )
            return

        if outcome.ok:
            if stage is FruitStage.COUNT:
                if claimed.run.quality_requested and profile.quality_enabled:
                    result = self._enqueue(claimed, FruitStage.QUALITY, now)
                    if result == "accepted":
                        return
                    # Quality could not be admitted: keep the count, record the gap.
                    self._finish(claimed, now, error="quality stage not admitted")
                    return
                self._finish(claimed, now)
            else:
                self._finish(claimed, now)
            return

        message = outcome.error or f"{stage.value} failed"
        if stage is FruitStage.COUNT:
            self._finish(claimed, now, error=message)
        else:
            # Counting already succeeded; a missing quality verdict is a gap,
            # not a lost run. The legacy runner behaved the same way.
            self._finish(claimed, now, error=message)

    def _prepare(self, claimed: ClaimedRun, now: float) -> Mapping[str, Any] | None:
        prepare = getattr(self.executor, "prepare", None)
        if not callable(prepare):
            return None
        try:
            prepared = prepare(
                StageRequest(
                    profile=claimed.profile,
                    run=claimed.run,
                    stage=FruitStage.COUNT,
                    now=now,
                )
            )
        except Exception as exc:  # noqa: BLE001 - fall back to sequential
            logger.warning(
                "fruit prepare failed run=%s error=%s", claimed.run.run_id, exc
            )
            return None
        return dict(prepared) if prepared else None

    def _parallel_stage_done(
        self,
        claimed: ClaimedRun,
        stage: FruitStage,
        outcome: Any,
        now: float,
        error: str | None,
    ) -> None:
        run_id = claimed.run.run_id
        key = "count" if stage is FruitStage.COUNT else "quality"
        with self._lock:
            state = self._parallel_state.get(run_id)
            if state is None:
                return
            state[key] = {"ok": bool(outcome and outcome.ok), "error": error}
            count_done = state["count"] is not None
            quality_done = state["quality"] is not None or not state["quality_expected"]
            if not (count_done and quality_done):
                return
            self._parallel_state.pop(run_id, None)
            self._finished.add(run_id)
            if len(self._finished) > 4096:
                # Late items only need to be recognized for the current burst.
                self._finished.clear()
                self._finished.add(run_id)
            count_failed = not state["count"]["ok"]
            quality_failed = (
                state["quality"] is not None and not state["quality"]["ok"]
            )
            count_error = state["count"]["error"]
            quality_error = (
                state["quality"]["error"] if state["quality"] is not None else None
            )
        final_error = count_error if count_failed else (
            quality_error if quality_failed else None
        )
        self._finish(claimed, now, error=final_error)

    def _finish(self, claimed: ClaimedRun, now: float, error: str | None = None) -> None:
        run = claimed.run
        count_record = self.stages.get(run.run_id, FruitStage.COUNT)
        quality_record = self.stages.get(run.run_id, FruitStage.QUALITY)
        count_ok = count_record is not None and count_record.status is StageStatus.SUCCEEDED
        quality_ok = quality_record is not None and quality_record.status is StageStatus.SUCCEEDED
        with self._lock:
            self._inflight.pop(run.run_id, None)
            self._prepared.pop(run.run_id, None)
            self._parallel_state.pop(run.run_id, None)

        if not count_ok:
            reason = error or (count_record.error if count_record else "count stage never ran")
            self.source.mark_run_failed(run.run_id, reason, now)
            self.source.mark_profile_failure(claimed.profile.camera_id, reason, now)
            self.metrics.failed += 1
            return

        quality_payload = quality_record.prediction if quality_ok else None
        if (
            self.settings.parallel_stages
            and quality_ok
            and quality_payload is not None
            and "counted_fruits_total" not in quality_payload
        ):
            # Quality ran before count finished, so the verdict was not merged in
            # the stage client. Merge the two results once, here. A fallback to
            # the sequential dependency already merged inside the client.
            try:
                from app.insights.service import merge_fruit_quality_with_counting

                quality_payload = merge_fruit_quality_with_counting(
                    dict(quality_payload), dict(count_record.prediction or {})
                )
            except Exception as exc:  # noqa: BLE001 - keep the raw verdict
                logger.warning(
                    "fruit merge failed run=%s error=%s", run.run_id, exc
                )

        try:
            self.executor.complete(
                run,
                count=count_record.prediction,
                quality=quality_payload,
                count_ref=count_record.artifact_ref,
                quality_ref=quality_record.artifact_ref if quality_ok else None,
                error=error,
            )
        except Exception as exc:  # noqa: BLE001 - finisher outage must be visible
            logger.error("fruit finisher failed run=%s error=%s", run.run_id, exc)
            self.source.mark_run_failed(run.run_id, str(exc), now)
            self.metrics.failed += 1
            return
        self.source.mark_run_succeeded(run.run_id, now)
        self.source.mark_profile_success(claimed.profile.camera_id, now)

    # -- inspection --------------------------------------------------------

    def status(self) -> Mapping[str, Any]:
        return {
            "enabled": self.settings.enabled,
            "stageMode": self.settings.stage_mode,
            "inflight": len(self._inflight),
            "scheduledSlots": self.settings.scheduled_slots,
            "manualReserved": self.settings.manual_reserved_slots,
            "samDepth": self.broker.depth(COUNT_QUEUE),
            "qualityDepth": self.broker.depth(QUALITY_QUEUE),
            "metrics": self.metrics.snapshot(),
        }


def _load_artifact(ref: str | None) -> bytes | None:
    if not ref:
        return None
    try:
        with open(ref, "rb") as handle:
            return handle.read()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Envelope construction
# ---------------------------------------------------------------------------


def build_stage_envelope(
    claimed: ClaimedRun,
    stage: FruitStage,
    settings: FruitSettings,
    broker: QueueBroker,
    now: float,
) -> QueueEnvelope:
    """One fruit stage as an ``inference_request`` envelope.

    ``frame_uri`` names the capture this stage will process. It is a placeholder
    until the S7 ring buffer lands: the SAM client captures the frame itself and
    the URI is the job identity, not a pixel source.
    """

    queue = stage.queue
    spec = broker.spec(queue)  # type: ignore[arg-type]
    profile = claimed.profile
    run = claimed.run
    roi = roi_from_pallet_corners(
        camera_id=profile.camera_id,
        corners=[{"x": x, "y": y} for x, y in profile.corners],
        roi_id=f"roi:pallet:{profile.camera_id}",
    )
    meta = MessageMeta(
        schema_version=SCHEMA_VERSION,
        message_id=str(uuid4()),
        trace_id=run.run_id,
        camera_id=profile.camera_id,
        site_id=settings.site_id,
        captured_at_utc=datetime.fromtimestamp(now, timezone.utc),
        monotonic_ts=now,
        ttl_ms=spec.ttl_ms,
        priority=Priority(spec.priority),
        roi_id=roi.roi_id,
    )
    frame = FrameEnvelope(
        meta=meta,
        frame_index=0,
        # Real size arrives with the captured frame in S7. The contract forbids 0.
        width=1,
        height=1,
        pixel_format="jpeg",
        frame_age_ms=0.0,
        frame_uri=f"fruit://{run.run_id}/{stage.value}",
    )
    task = "sam_fruit" if stage is FruitStage.COUNT else "vlm_fruit"
    request = InferenceRequest(
        meta=meta,
        task=task,
        model=ModelDescriptor(
            model_id=settings.sam_model_id if stage is FruitStage.COUNT else settings.quality_model_id,
            model_version="s5",
            task=task,
            runtime="onnxruntime" if stage is FruitStage.COUNT else "transformers",
            precision="fp16",
            resident=True,
        ),
        roi=roi,
        frames=(frame,),
        deadline_ms=min(600_000, int(settings.stage_timeout_seconds * 1000)),
        idempotency_key=f"{run.run_id}:{stage.value}",
        max_new_tokens=64 if task == "vlm_fruit" else None,
    )
    return QueueEnvelope(
        meta=meta,
        queue=queue,  # type: ignore[arg-type]
        payload_kind="inference_request",
        payload=request,
        enqueued_at_utc=datetime.fromtimestamp(now, timezone.utc),
        attempt=0,
        max_attempts=spec.max_attempts,
        dedupe_key=f"{stage.value}:{profile.camera_id}",
        drop_policy=spec.drop_policy,
    )


# ---------------------------------------------------------------------------
# Runtime assembly
# ---------------------------------------------------------------------------


@dataclass
class FruitRuntime:
    dispatcher: FruitDispatcher
    consumers: int = 2
    _stop: threading.Event = field(default_factory=threading.Event)
    _threads: list[threading.Thread] = field(default_factory=list)

    def start(self) -> None:
        for index in range(self.consumers):
            thread = threading.Thread(
                target=self._loop, name=f"fruit-consumer-{index}", daemon=True
            )
            thread.start()
            self._threads.append(thread)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.dispatcher.consume(max_items=1, timeout=0.5) == 0:
                    continue
            except Exception:  # noqa: BLE001 - keep consuming
                logger.exception("fruit consumer loop error")
                time.sleep(0.05)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._threads.clear()

    def handler(self, job: Job) -> None:
        """Scheduler handler: claim and enqueue only. It never runs a model."""

        report = self.dispatcher.sweep()
        if report.due or report.manual:
            logger.info(
                "fruit sweep due=%d enqueued=%d manual=%d refused=%d stale=%d",
                report.due,
                report.enqueued,
                report.manual,
                report.refused,
                report.stale,
            )

    def status(self) -> Mapping[str, Any]:
        return self.dispatcher.status()


def build_fruit_runtime(
    environ: Mapping[str, str] | None = None,
    *,
    source: FruitSource | None = None,
    broker: QueueBroker | None = None,
    stages: StageStore | None = None,
    artifacts: ArtifactStore | None = None,
    sam: StageClient | None = None,
    quality: StageClient | None = None,
    finisher: RunFinisher | None = None,
    clock: Clock = time.time,
) -> FruitRuntime | None:
    """Assemble the sampler from env. Returns ``None`` when the flag is off."""

    settings = FruitSettings.from_environ(environ)
    if not settings.enabled:
        return None

    cadence = FruitCadence(
        jitter_ratio=settings.jitter_ratio,
        jitter_window_seconds=settings.jitter_window_seconds,
    )
    if source is None:
        if settings.backend == "memory":
            source = InMemoryFruitSource(cadence=cadence)
        else:
            if settings.backend == "postgres" and not settings.database_url:
                raise RuntimeError(
                    "fruit backend 'postgres' requires VIDEO_ANALYTICS_FRUIT_DATABASE_URL"
                )
            source = SqlFruitSource(
                settings.database_url if settings.backend == "postgres" else settings.sqlite_path,
                cadence=cadence,
                dialect=settings.backend,
                auto_schema=settings.auto_schema,
            )
    if broker is None:
        broker = InMemoryBroker(clock=clock)
    if stages is None:
        stages = (
            InMemoryStageStore()
            if settings.backend == "memory"
            else SqlStageStore(
                settings.database_url if settings.backend == "postgres" else settings.sqlite_path,
                dialect=settings.backend,
                auto_schema=settings.auto_schema,
            )
        )
    if artifacts is None:
        artifacts = (
            InMemoryArtifactStore()
            if settings.backend == "memory"
            else ProcessedFrameStore(settings.artifact_root)
        )
    if sam is None or quality is None:
        http = HttpFruitStages(
            sam_base_url=settings.sam_base_url,
            analytics_base_url=settings.analytics_base_url,
            timeout_seconds=settings.stage_timeout_seconds,
            clock=clock,
        )
        sam = sam or http
        quality = quality or http
    if finisher is None:
        finisher = (
            RecordingFinisher()
            if settings.backend == "memory"
            else PlatformRunFinisher(
                base_url=settings.platform_base_url, secret=settings.finisher_secret
            )
        )

    metrics = FruitMetrics()
    executor = FruitRunExecutor(
        sam=sam,
        quality=quality,
        artifacts=artifacts,
        stages=stages,
        finisher=finisher,
        settings=settings,
        metrics=metrics,
        clock=clock,
    )
    dispatcher = FruitDispatcher(
        source=source,
        broker=broker,
        executor=executor,
        stages=stages,
        settings=settings,
        metrics=metrics,
        cadence=cadence,
        clock=clock,
    )
    return FruitRuntime(
        dispatcher=dispatcher,
        consumers=settings.max_in_flight,
    )


def attach_to_scheduler(
    scheduler: Scheduler,
    runtime: FruitRuntime,
    settings: FruitSettings,
) -> Job:
    """Register exactly one leased sweep job. Cadence lives in the lease, not a web tick."""

    return scheduler.register(
        job_id="fruit.sweep",
        pool="fruit",
        interval_seconds=settings.sweep_interval_seconds,
        payload={"camera_id": "fruit.sweep"},
        spread=False,
    )
