"""Postprocess trigger engine (S4).

Public surface:
- ``IncidentSettings``: config-driven cadence, thresholds, and the trigger switch.
- ``TriggerEngine``: rules -> cooldown -> dedupe -> global cap -> ``q.vlm.incident``.
- ``EvidenceWindow`` / providers: ring-buffer contract with a current-source fallback.

The engine owns incident decisions. Model clients and both frontends do not.
"""

from app.postprocess.admission import AdmissionDecision, GlobalRateLimiter
from app.postprocess.cooldown import CooldownDecision, CooldownTracker
from app.postprocess.engine import (
    INCIDENT_QUEUE,
    TriggerDispatch,
    TriggerEngine,
    TriggerMetrics,
    TriggerOutcome,
)
from app.postprocess.evidence import (
    CurrentSourceEvidence,
    EvidenceProvider,
    EvidenceWindow,
    RingBufferEvidence,
    resolve_evidence_window,
)
from app.postprocess.observation import (
    LightObservation,
    QueueObservation,
    observation_from_metrics,
    proximity_ratio,
)
from app.postprocess.rules import (
    ALL_RULES,
    CONDITION_RULE_IDS,
    RuleDefinition,
    RuleSignal,
    crowding_condition,
    dedupe_key,
    evaluate,
)
from app.postprocess.settings import (
    IncidentSettings,
    PeriodicSettings,
    TriggerSettings,
)
from app.postprocess.state import GateDecision, TriggerGate

__all__ = [
    "ALL_RULES",
    "CONDITION_RULE_IDS",
    "INCIDENT_QUEUE",
    "AdmissionDecision",
    "CooldownDecision",
    "CooldownTracker",
    "CurrentSourceEvidence",
    "EvidenceProvider",
    "EvidenceWindow",
    "GateDecision",
    "GlobalRateLimiter",
    "IncidentSettings",
    "LightObservation",
    "PeriodicSettings",
    "QueueObservation",
    "RingBufferEvidence",
    "RuleDefinition",
    "RuleSignal",
    "TriggerDispatch",
    "TriggerEngine",
    "TriggerGate",
    "TriggerMetrics",
    "TriggerOutcome",
    "TriggerSettings",
    "crowding_condition",
    "dedupe_key",
    "evaluate",
    "observation_from_metrics",
    "proximity_ratio",
    "resolve_evidence_window",
]
