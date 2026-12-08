"""Trigger engine: rules, cooldown, dedupe, cap, and the HIGH incident queue.

Layering (each layer has exactly one job):

1. rules        -> is the condition present?
2. trigger gate -> is now the moment to evaluate a crowding condition?
3. cooldown     -> has this dedupe key fired too recently?
4. dedupe key   -> is the same job already in flight? (queue admission)
5. global cap   -> is there GPU budget left this minute?
6. admission    -> bounded ``q.vlm.incident`` with HIGH priority

Nothing here calls a model, opens a stream, or reads the database. Invalid
input is dead-lettered with its trace id, never raised into the light path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from app.contracts.base import SCHEMA_VERSION, MessageMeta, Priority
from app.contracts.schemas import (
    Measurement,
    QueueEnvelope,
    TriggerEvent,
)
from app.core.models import Event
from app.postprocess.admission import GlobalRateLimiter
from app.observability.registry import global_registry
from app.postprocess.cooldown import CooldownTracker
from app.postprocess.evidence import (
    EvidenceProvider,
    EvidenceWindow,
    resolve_evidence_window,
)
from app.postprocess.observation import LightObservation, observation_from_metrics
from app.postprocess.rules import (
    ALL_RULES,
    CONDITION_RULE_IDS,
    RULE_VERSION,
    RuleSignal,
    crowding_condition,
    dedupe_key,
    evaluate,
)
from app.postprocess.settings import IncidentSettings
from app.postprocess.state import GateDecision, TriggerGate
from app.queue.broker import EnqueuedItem, EnqueueResult, QueueBroker

INCIDENT_QUEUE = "q.vlm.incident"
POSTPROCESS_QUEUE = "q.postprocess"
INVALID_RULE_ID = "rule.invalid_event"


@dataclass(frozen=True, slots=True)
class TriggerDispatch:
    """One admitted incident job plus the evidence it may read."""

    event: TriggerEvent
    envelope: QueueEnvelope
    evidence: EvidenceWindow | None = None


@dataclass(frozen=True, slots=True)
class TriggerOutcome:
    """Observable result of one light pass."""

    camera_id: str
    fired: tuple[TriggerDispatch, ...] = ()
    condition: bool = False
    disabled: bool = False
    gate: GateDecision | None = None
    diagnostics: Mapping[str, float] = field(default_factory=dict)
    suppressed: Mapping[str, int] = field(default_factory=dict)


class TriggerMetrics:
    """Bounded-label counters for the trigger path."""

    # Fixed mapping from an internal counter to a bounded ``kind`` label.
    _MIRROR = {
        "passes_total": "pass",
        "fired_total": "fired",
        "trigger_disabled_total": "trigger_disabled",
        "suppressed_cooldown_total": "suppressed_cooldown",
        "suppressed_cap_total": "suppressed_cap",
        "suppressed_queue_dedupe_total": "suppressed_dedupe",
        "dropped_expired_total": "dropped_expired",
        "dropped_queue_full_total": "dropped_queue_full",
        "invalid_dlq_total": "invalid_dlq",
        "evidence_unavailable_total": "evidence_unavailable",
        "periodic_due_total": "periodic_due",
    }

    def __init__(self) -> None:
        self.counters: dict[str, int] = {
            "passes_total": 0,
            "fired_total": 0,
            "trigger_disabled_total": 0,
            "suppressed_cooldown_total": 0,
            "suppressed_cap_total": 0,
            "suppressed_queue_dedupe_total": 0,
            "dropped_expired_total": 0,
            "dropped_queue_full_total": 0,
            "invalid_dlq_total": 0,
            "evidence_unavailable_total": 0,
            "periodic_due_total": 0,
        }

    def increment(self, name: str, amount: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + amount
        kind = self._MIRROR.get(name)
        if kind is not None:
            global_registry().inc(
                "video_trigger_events_total",
                {"kind": kind},
                amount,
                help_text="Trigger path events by kind.",
            )

    def snapshot(self) -> Mapping[str, int]:
        return dict(self.counters)


class TriggerEngine:
    """Owns every incident trigger decision for the fleet."""

    def __init__(
        self,
        settings: IncidentSettings,
        broker: QueueBroker,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] | None = None,
        ring_buffer: EvidenceProvider | None = None,
        current_source: EvidenceProvider | None = None,
        evidence_frames: int = 8,
        evidence_span_seconds: float = 6.0,
        metrics: TriggerMetrics | None = None,
    ) -> None:
        self.settings = settings
        self.broker = broker
        self._clock = clock
        self._wall_clock = wall_clock or (lambda: datetime.now(timezone.utc))
        self._ring_buffer = ring_buffer
        self._current_source = current_source
        self._evidence_frames = max(1, evidence_frames)
        self._evidence_span = evidence_span_seconds
        self.metrics = metrics or TriggerMetrics()
        trigger = settings.trigger
        self.cooldown = CooldownTracker(clock=clock)
        self.gate = TriggerGate(
            repeat_seconds=trigger.repeat_seconds,
            clear_after_seconds=trigger.clear_after_seconds,
            clock=clock,
        )
        self.limiter = GlobalRateLimiter(
            jobs_per_minute=trigger.global_jobs_per_minute, clock=clock
        )

    # -- cadence ---------------------------------------------------------
    def periodic_due(self, camera_id: str, *, now: float | None = None) -> float | None:
        """Next periodic incident slot (default 120s, config-driven)."""

        moment = self._clock() if now is None else float(now)
        due = self.settings.periodic.next_due(camera_id, moment)
        if due is not None:
            self.metrics.increment("periodic_due_total")
        return due

    # -- ingest ----------------------------------------------------------
    def ingest(self, observation: LightObservation) -> TriggerOutcome:
        """Evaluate one light pass and enqueue at most the admitted jobs."""

        self.metrics.increment("passes_total")
        if not self.settings.enabled:
            self.metrics.increment("trigger_disabled_total")
            return TriggerOutcome(camera_id=observation.camera_id, disabled=True)

        signals, diagnostics = evaluate(observation, self.settings.trigger)
        condition = crowding_condition(signals)
        moment = self._clock()
        gate = self.gate.poll(observation.camera_id, condition, now=moment)

        suppressed = {
            "cooldown": 0,
            "global_cap": 0,
            "queue_dedupe": 0,
            "expired": 0,
            "queue_full": 0,
        }
        dispatches: list[TriggerDispatch] = []
        for signal in signals:
            if (
                signal.rule.rule_id in CONDITION_RULE_IDS
                and condition
                and not gate.fire
            ):
                # The gate owns the 30s cadence of the crowding condition. Event
                # rules (intrusion, queue, anomaly) are never gated by it.
                continue
            dispatch = self._admit_signal(
                observation, signal, moment=moment, suppressed=suppressed
            )
            if dispatch is not None:
                dispatches.append(dispatch)

        return TriggerOutcome(
            camera_id=observation.camera_id,
            fired=tuple(dispatches),
            condition=condition,
            gate=gate,
            diagnostics=diagnostics,
            suppressed=suppressed,
        )

    def ingest_metrics(
        self,
        metrics: Mapping[str, Any],
        *,
        camera_id: str,
        site_id: str | None = None,
        events: Sequence[Event] = (),
        captured_at_utc: datetime | None = None,
        monotonic_ts: float | None = None,
        frame_width: int = 1920,
        frame_height: int = 1080,
    ) -> TriggerOutcome:
        """Adapter for the existing light metrics mapping."""

        observation = observation_from_metrics(
            metrics,
            camera_id=camera_id,
            site_id=site_id or self.settings.site_id,
            captured_at_utc=captured_at_utc or self._wall_clock(),
            monotonic_ts=self._clock() if monotonic_ts is None else monotonic_ts,
            events=events,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        return self.ingest(observation)

    def ingest_event(self, event: Event, *, site_id: str | None = None) -> TriggerOutcome | None:
        """Adapter for one analytics ``Event``.

        An event that cannot become a valid observation is dead-lettered, so a
        malformed producer cannot break the light path or vanish silently.
        """

        try:
            captured = datetime.fromtimestamp(float(event.timestamp), timezone.utc)
            observation = observation_from_metrics(
                {},
                camera_id=event.camera_id,
                site_id=site_id or self.settings.site_id,
                captured_at_utc=captured,
                monotonic_ts=float(event.timestamp),
                events=(event,),
            )
        except (TypeError, ValueError, OverflowError, OSError) as exc:
            self.dead_letter(
                reason="rejected",
                camera_id=getattr(event, "camera_id", "") or "unknown-camera",
                trace_id=getattr(event, "event_id", "") or f"trigger-{uuid4().hex}",
                detail=f"{type(exc).__name__}: {exc}",
            )
            return None
        return self.ingest(observation)

    # -- internals -------------------------------------------------------
    def _admit_signal(
        self,
        observation: LightObservation,
        signal: RuleSignal,
        *,
        moment: float,
        suppressed: dict[str, int],
    ) -> TriggerDispatch | None:
        trigger = self.settings.trigger
        rule = signal.rule
        key = dedupe_key(
            observation.camera_id,
            rule.rule_id,
            zone_id=signal.zone_id,
            track_id=signal.track_id,
        )
        cooldown = trigger.rule_cooldown(rule.rule_id, rule.cooldown_sec)
        decision = self.cooldown.check(key, cooldown, now=moment)
        if not decision.allowed:
            suppressed["cooldown"] += 1
            self.metrics.increment("suppressed_cooldown_total")
            return None

        admission = self.limiter.check(now=moment)
        if not admission.allowed:
            suppressed["global_cap"] += 1
            self.metrics.increment("suppressed_cap_total")
            return None

        evidence = resolve_evidence_window(
            camera_id=observation.camera_id,
            captured_at_utc=observation.captured_at_utc,
            frames=self._evidence_frames,
            ring_buffer=self._ring_buffer,
            current_source=self._current_source,
            span_seconds=self._evidence_span,
        )
        if evidence is None:
            self.metrics.increment("evidence_unavailable_total")

        event = self._build_event(observation, signal, key, int(cooldown))
        envelope = self._build_envelope(event, key)
        result = self.broker.enqueue(envelope)
        if not result.accepted:
            self._count_rejection(result, suppressed)
            return None

        # Record the cooldown only after the queue accepted the job. A rejected
        # job must not silence the rule for the next interval.
        self.cooldown.admit(key, cooldown, now=moment)
        self.limiter.admit(now=moment)
        self.metrics.increment("fired_total")
        return TriggerDispatch(event=event, envelope=envelope, evidence=evidence)

    def _count_rejection(
        self, result: EnqueueResult, suppressed: dict[str, int]
    ) -> None:
        reason = result.reason or "rejected"
        if reason == "duplicate":
            suppressed["queue_dedupe"] += 1
            self.metrics.increment("suppressed_queue_dedupe_total")
        elif reason == "expired":
            suppressed["expired"] += 1
            self.metrics.increment("dropped_expired_total")
        elif reason == "queue_full":
            suppressed["queue_full"] += 1
            self.metrics.increment("dropped_queue_full_total")

    def _build_event(
        self,
        observation: LightObservation,
        signal: RuleSignal,
        key: str,
        cooldown_sec: int,
    ) -> TriggerEvent:
        return TriggerEvent(
            meta=self._meta(observation, roi_id=signal.roi_id),
            event_type=signal.rule.event_type,
            rule_id=signal.rule.rule_id,
            rule_version=RULE_VERSION,
            dedup_key=key,
            cooldown_sec=max(0, min(cooldown_sec, 86_400)),
            measurements=signal.measurements,
        )

    def _build_envelope(self, event: TriggerEvent, key: str) -> QueueEnvelope:
        spec = self.broker.spec(INCIDENT_QUEUE)
        return QueueEnvelope(
            meta=event.meta,
            queue=INCIDENT_QUEUE,
            payload_kind="trigger_event",
            payload=event,
            enqueued_at_utc=self._wall_clock(),
            attempt=0,
            max_attempts=spec.max_attempts,
            dedupe_key=key,
            drop_policy=spec.drop_policy,
        )

    def _meta(self, observation: LightObservation, *, roi_id: str) -> MessageMeta:
        return MessageMeta(
            schema_version=SCHEMA_VERSION,
            message_id=str(uuid4()),
            trace_id=self._trace_id(observation),
            camera_id=observation.camera_id,
            site_id=observation.site_id,
            captured_at_utc=observation.captured_at_utc,
            monotonic_ts=observation.monotonic_ts,
            ttl_ms=self.settings.ttl_ms,
            priority=Priority.INCIDENT,
            roi_id=roi_id,
        )

    @staticmethod
    def _trace_id(observation: LightObservation) -> str:
        for event in observation.events:
            if event.event_id:
                return str(event.event_id)
        return f"trigger-{uuid4().hex}"

    # -- dead letter -----------------------------------------------------
    def dead_letter(
        self,
        *,
        reason: str,
        camera_id: str,
        trace_id: str,
        detail: str | None = None,
    ) -> bool:
        """Move an invalid or unprocessable message to the postprocess DLQ.

        The record keeps ``trace_id`` and ``camera_id`` so a lost event is
        traceable end to end, and is counted by reason.
        """

        spec = self.broker.spec(POSTPROCESS_QUEUE)
        meta = MessageMeta(
            schema_version=SCHEMA_VERSION,
            message_id=str(uuid4()),
            trace_id=trace_id or f"trace-{uuid4().hex}",
            camera_id=camera_id or "unknown-camera",
            site_id=self.settings.site_id,
            captured_at_utc=self._wall_clock(),
            monotonic_ts=max(0.0, self._clock()),
            ttl_ms=spec.ttl_ms,
            priority=Priority.POSTPROCESS,
            roi_id="roi:full-frame",
        )
        payload = TriggerEvent(
            meta=meta,
            event_type="explicit_event",
            rule_id=INVALID_RULE_ID,
            rule_version=RULE_VERSION,
            dedup_key=f"invalid|{trace_id or uuid4().hex}",
            cooldown_sec=0,
            measurements=(
                Measurement(
                    key="detail_length",
                    value=float(len(detail or "")),
                    unit="chars",
                ),
            ),
        )
        envelope = QueueEnvelope(
            meta=meta,
            queue=POSTPROCESS_QUEUE,
            payload_kind="trigger_event",
            payload=payload,
            enqueued_at_utc=self._wall_clock(),
            attempt=spec.max_attempts,
            max_attempts=spec.max_attempts,
            dedupe_key=None,
            drop_policy=spec.drop_policy,
        )
        expires_at = envelope.enqueued_at_utc.timestamp() + spec.ttl_ms / 1000.0
        self.broker.nack(
            EnqueuedItem(envelope=envelope, expires_at=expires_at), reason
        )
        self.metrics.increment("invalid_dlq_total")
        return True

    # -- observability ---------------------------------------------------
    def snapshot(self) -> Mapping[str, Any]:
        return {
            "enabled": self.settings.enabled,
            "periodic_interval_seconds": self.settings.periodic.interval_seconds,
            "repeat_seconds": self.settings.trigger.repeat_seconds,
            "clear_after_seconds": self.settings.trigger.clear_after_seconds,
            "counters": self.metrics.snapshot(),
            "cooldown_keys": len(self.cooldown),
            "rate_limit": self.limiter.snapshot(now=self._clock()),
            "gate": self.gate.snapshot(),
            "rules": [
                {
                    "rule_id": rule.rule_id,
                    "event_type": rule.event_type,
                    "scope": rule.scope,
                    "cooldown_sec": self.settings.trigger.rule_cooldown(
                        rule.rule_id, rule.cooldown_sec
                    ),
                }
                for rule in ALL_RULES
            ],
        }
