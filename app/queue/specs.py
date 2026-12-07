"""Bounded queue policies from PLANNING section 6.

Every queue in this module has an explicit ``max_depth``, ``ttl_ms``,
``drop_policy``, ``max_attempts`` and an owner. There is no default that
produces an unbounded queue.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from typing import Mapping

from app.contracts.base import Priority
from app.contracts.schemas import DropPolicy, QueueName

QUEUE_NAMES: tuple[QueueName, ...] = (
    "q.rt.light",
    "q.sam.fruit",
    "q.vlm.incident",
    "q.vlm.fruit",
    "q.postprocess",
)

_DROP_POLICIES: frozenset[str] = frozenset({"oldest", "expired", "dlq"})


@dataclass(frozen=True, slots=True)
class QueueSpec:
    """One bounded queue contract. Priorities match ``Priority``."""

    name: QueueName
    priority: int
    max_depth: int
    ttl_ms: int
    drop_policy: DropPolicy
    max_attempts: int
    dedupe_keyed: bool = False
    aging_after_ms: int = 60_000
    aging_interval_ms: int = 10_000
    dlq_max_depth: int = 1024

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ValueError(f"queue {self.name}: max_depth must be >= 1")
        if not 1 <= self.ttl_ms <= 86_400_000:
            raise ValueError(f"queue {self.name}: ttl_ms must be in [1, 86400000]")
        if self.drop_policy not in _DROP_POLICIES:
            raise ValueError(f"queue {self.name}: unknown drop_policy {self.drop_policy!r}")
        if not 0 <= self.max_attempts <= 10:
            raise ValueError(f"queue {self.name}: max_attempts must be in [0, 10]")
        if self.drop_policy == "dlq" and self.max_attempts == 0:
            raise ValueError(f"queue {self.name}: dlq policy requires max_attempts > 0")
        if not 0 <= int(self.priority) <= 99:
            raise ValueError(f"queue {self.name}: priority must be in [0, 99]")
        if self.aging_after_ms < 0 or self.aging_interval_ms < 1:
            raise ValueError(f"queue {self.name}: aging must be non-negative and periodic")
        if self.dlq_max_depth < 1:
            raise ValueError(f"queue {self.name}: dlq_max_depth must be >= 1")

    def with_overrides(
        self,
        *,
        max_depth: int | None = None,
        ttl_ms: int | None = None,
        drop_policy: DropPolicy | None = None,
        max_attempts: int | None = None,
        dedupe_keyed: bool | None = None,
    ) -> "QueueSpec":
        return replace(
            self,
            max_depth=self.max_depth if max_depth is None else max_depth,
            ttl_ms=self.ttl_ms if ttl_ms is None else ttl_ms,
            drop_policy=self.drop_policy if drop_policy is None else drop_policy,
            max_attempts=self.max_attempts if max_attempts is None else max_attempts,
            dedupe_keyed=self.dedupe_keyed if dedupe_keyed is None else dedupe_keyed,
        )


def _light_workers(environ: Mapping[str, str]) -> int:
    try:
        return max(1, int(environ.get("QUEUE_LIGHT_WORKERS", "4")))
    except ValueError:
        return 4


def default_specs(
    environ: Mapping[str, str] | None = None,
    *,
    light_workers: int | None = None,
) -> dict[QueueName, QueueSpec]:
    """Return one spec per queue. Depth, TTL, and aging are config-driven."""

    env = os.environ if environ is None else environ
    workers = max(1, light_workers) if light_workers is not None else _light_workers(env)
    specs: dict[QueueName, QueueSpec] = {
        "q.rt.light": QueueSpec(
            name="q.rt.light",
            priority=int(Priority.LIGHT),
            max_depth=2 * workers,
            ttl_ms=400,
            drop_policy="oldest",
            max_attempts=0,
            aging_after_ms=0,
            aging_interval_ms=10_000,
        ),
        "q.sam.fruit": QueueSpec(
            name="q.sam.fruit",
            priority=int(Priority.SAM_FRUIT),
            max_depth=32,
            ttl_ms=600_000,
            drop_policy="oldest",
            max_attempts=1,
            dedupe_keyed=True,
        ),
        "q.vlm.incident": QueueSpec(
            name="q.vlm.incident",
            priority=int(Priority.INCIDENT),
            max_depth=64,
            ttl_ms=60_000,
            drop_policy="expired",
            max_attempts=1,
            dedupe_keyed=True,
        ),
        "q.vlm.fruit": QueueSpec(
            name="q.vlm.fruit",
            priority=int(Priority.FRUIT),
            max_depth=32,
            ttl_ms=900_000,
            drop_policy="oldest",
            max_attempts=1,
        ),
        "q.postprocess": QueueSpec(
            name="q.postprocess",
            priority=int(Priority.POSTPROCESS),
            max_depth=256,
            ttl_ms=300_000,
            drop_policy="dlq",
            max_attempts=3,
        ),
    }
    for name, spec in specs.items():
        specs[name] = _apply_env_overrides(spec, env)
    return specs


def _env_key(name: str, suffix: str) -> str:
    return f"QUEUE_{suffix}_{name.replace('.', '_').upper()}"


def _apply_env_overrides(spec: QueueSpec, environ: Mapping[str, str]) -> QueueSpec:
    """Allow depth and TTL tuning without a code change."""

    max_depth = environ.get(_env_key(spec.name, "MAX_DEPTH"))
    ttl_ms = environ.get(_env_key(spec.name, "TTL_MS"))
    overrides: dict[str, int] = {}
    if max_depth is not None:
        overrides["max_depth"] = int(max_depth)
    if ttl_ms is not None:
        overrides["ttl_ms"] = int(ttl_ms)
    return spec.with_overrides(**overrides) if overrides else spec


def get_spec(name: QueueName, specs: Mapping[QueueName, QueueSpec] | None = None) -> QueueSpec:
    table = default_specs() if specs is None else specs
    try:
        return table[name]
    except KeyError as exc:
        raise KeyError(f"unknown queue {name!r}") from exc
