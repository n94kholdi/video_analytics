"""Incident rules. Pure functions over one light observation.

Rules decide *that* a condition is present. They do not decide whether the job
is admitted: cooldown, dedupe, and the global cap are separate layers in the
engine. No rule calls a model or opens a stream.

Rule ids are stable wire identifiers: they travel in ``TriggerEvent.rule_id``
and in the dedupe key, so renaming one is a contract change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from app.contracts.base import ROI_FULL_FRAME
from app.contracts.schemas import Measurement
from app.postprocess.observation import LightObservation, proximity_ratio
from app.postprocess.settings import TriggerSettings

RuleScope = Literal["camera", "zone", "track"]
RuleEventType = Literal[
    "unauthorized_entry", "crowding", "queue_threshold", "explicit_event", "fruit_ready"
]

RULE_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class RuleDefinition:
    """Identity and default cadence of one rule."""

    rule_id: str
    event_type: RuleEventType
    scope: RuleScope
    cooldown_sec: float
    description: str = ""


@dataclass(frozen=True, slots=True)
class RuleSignal:
    """One rule fired for one scope. Not yet admitted."""

    rule: RuleDefinition
    zone_id: str | None = None
    track_id: int | None = None
    measurements: tuple[Measurement, ...] = ()

    @property
    def scope_value(self) -> str:
        if self.zone_id:
            return f"zone:{self.zone_id}"
        if self.track_id is not None:
            return f"track:{self.track_id}"
        return "camera"

    @property
    def roi_id(self) -> str:
        return f"roi:zone:{self.zone_id}" if self.zone_id else ROI_FULL_FRAME


INTRUSION = RuleDefinition(
    rule_id="rule.intrusion.confirmed",
    event_type="unauthorized_entry",
    scope="zone",
    cooldown_sec=60.0,
    description="Confirmed entry into a restricted zone.",
)
QUEUE_OVERFLOW = RuleDefinition(
    rule_id="rule.queue.overflow",
    event_type="queue_threshold",
    scope="zone",
    cooldown_sec=120.0,
    description="Queue people at or above the overflow threshold.",
)
PERSON_COUNT = RuleDefinition(
    rule_id="rule.crowd.people_count",
    event_type="crowding",
    scope="camera",
    cooldown_sec=30.0,
    description="People count at or above the configured threshold.",
)
PROXIMITY = RuleDefinition(
    rule_id="rule.crowd.proximity",
    event_type="crowding",
    scope="camera",
    cooldown_sec=30.0,
    description="Close-pair ratio at or above the configured threshold.",
)
ANOMALY = RuleDefinition(
    rule_id="rule.anomaly.flag",
    event_type="explicit_event",
    scope="camera",
    cooldown_sec=300.0,
    description="Anomaly model flag is raised.",
)

ALL_RULES: tuple[RuleDefinition, ...] = (
    INTRUSION,
    QUEUE_OVERFLOW,
    PERSON_COUNT,
    PROXIMITY,
    ANOMALY,
)

#: Rules whose signal is a continuous condition gated by the 30s/60s trigger.
CONDITION_RULE_IDS: frozenset[str] = frozenset(
    {PERSON_COUNT.rule_id, PROXIMITY.rule_id}
)


def dedupe_key(
    camera_id: str,
    rule_id: str,
    *,
    zone_id: str | None = None,
    track_id: int | None = None,
) -> str:
    """``camera_id + rule_id + zone/track`` from PLANNING section 6.

    A camera-wide rule uses the literal scope ``camera`` so the key is never
    ambiguous between "no zone" and "empty zone".
    """

    scope = f"zone:{zone_id}" if zone_id else (
        f"track:{track_id}" if track_id is not None else "camera"
    )
    return f"{camera_id}|{rule_id}|{scope}"


def evaluate(
    observation: LightObservation, settings: TriggerSettings
) -> tuple[list[RuleSignal], dict[str, float]]:
    """Evaluate every enabled rule once.

    Returns the signals plus the measurements used for the crowding condition,
    so a caller can log why the trigger is active without re-computing.
    """

    signals: list[RuleSignal] = []
    signals.extend(_intrusion(observation))
    signals.extend(_queue_overflow(observation, settings))
    signals.extend(_person_count(observation, settings))
    signals.extend(_proximity(observation, settings))
    if settings.anomaly_enabled:
        signals.extend(_anomaly(observation))

    ratio = proximity_ratio(
        observation.foot_points,
        observation.frame_width,
        observation.frame_height,
        settings.proximity_distance_ratio,
    )
    diagnostics = {
        "people_count": float(observation.people_count),
        "proximity_ratio": ratio,
        "people_count_threshold": float(settings.people_count_threshold),
        "proximity_ratio_threshold": settings.proximity_ratio_threshold,
    }
    return signals, diagnostics


def crowding_condition(signals: Iterable[RuleSignal]) -> bool:
    """True while either crowding condition holds, so the trigger stays active."""

    return any(signal.rule.rule_id in CONDITION_RULE_IDS for signal in signals)


def _intrusion(observation: LightObservation) -> list[RuleSignal]:
    zones = {zone for zone in observation.zones if zone}
    for event in observation.events:
        if event.event_type == "restricted_area_confirmed" and event.zone_id:
            zones.add(event.zone_id)
    return [
        RuleSignal(
            rule=INTRUSION,
            zone_id=zone,
            measurements=(Measurement(key="zone_entries", value=1.0),),
        )
        for zone in sorted(zones)
    ]


def _queue_overflow(
    observation: LightObservation, settings: TriggerSettings
) -> list[RuleSignal]:
    signals: list[RuleSignal] = []
    for queue in observation.queues:
        threshold = queue.threshold or settings.queue_overflow_threshold
        overflowing = queue.overflow or (threshold is not None and queue.people >= threshold)
        if not overflowing:
            continue
        signals.append(
            RuleSignal(
                rule=QUEUE_OVERFLOW,
                zone_id=queue.queue_id,
                measurements=(
                    Measurement(key="queue_people", value=float(queue.people)),
                    Measurement(
                        key="queue_threshold",
                        value=float(threshold if threshold is not None else 0),
                    ),
                ),
            )
        )
    return signals


def _person_count(
    observation: LightObservation, settings: TriggerSettings
) -> list[RuleSignal]:
    if observation.people_count < settings.people_count_threshold:
        return []
    return [
        RuleSignal(
            rule=PERSON_COUNT,
            measurements=(
                Measurement(key="people_count", value=float(observation.people_count)),
                Measurement(
                    key="people_count_threshold",
                    value=float(settings.people_count_threshold),
                ),
            ),
        )
    ]


def _proximity(
    observation: LightObservation, settings: TriggerSettings
) -> list[RuleSignal]:
    ratio = proximity_ratio(
        observation.foot_points,
        observation.frame_width,
        observation.frame_height,
        settings.proximity_distance_ratio,
    )
    if ratio < settings.proximity_ratio_threshold:
        return []
    return [
        RuleSignal(
            rule=PROXIMITY,
            measurements=(
                Measurement(key="proximity_ratio", value=ratio, unit="ratio"),
                Measurement(
                    key="proximity_ratio_threshold",
                    value=settings.proximity_ratio_threshold,
                    unit="ratio",
                ),
            ),
        )
    ]


def _anomaly(observation: LightObservation) -> list[RuleSignal]:
    flagged = observation.anomaly or any(
        event.event_type in {"anomaly_flagged", "anomaly_detected"}
        for event in observation.events
    )
    if not flagged:
        return []
    return [
        RuleSignal(
            rule=ANOMALY,
            measurements=(Measurement(key="anomaly_flag", value=1.0, unit="flag"),),
        )
    ]


def rule_by_id(rule_id: str) -> RuleDefinition | None:
    for rule in ALL_RULES:
        if rule.rule_id == rule_id:
            return rule
    return None
