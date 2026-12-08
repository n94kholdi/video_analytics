"""Bounded-label metric registry shared by the observability endpoint.

Every family is declared once with a type and a help string. Labels are checked
against a small cardinality contract, so a caller cannot turn a trace id or a
free-form error message into a label. Latency is kept as a rolling window and
exposed as p50/p95/p99: averages do not satisfy the S8 gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import re
import threading
from typing import Iterable, Mapping

MAX_LABEL_KEYS = 16
MAX_LABEL_VALUE = 128
DEFAULT_WINDOW = 4096
_LABEL_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_METRIC_NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


class MetricContractError(ValueError):
    """A metric name or label violates the bounded-cardinality contract."""


def _check_name(name: str) -> str:
    if not _METRIC_NAME.match(name):
        raise MetricContractError(f"bad metric name: {name!r}")
    return name


def _check_labels(labels: Mapping[str, str] | None) -> dict[str, str]:
    if not labels:
        return {}
    if len(labels) > MAX_LABEL_KEYS:
        raise MetricContractError(f"too many label keys: {len(labels)}")
    out: dict[str, str] = {}
    for key, raw in labels.items():
        if not _LABEL_NAME.match(key):
            raise MetricContractError(f"bad label name: {key!r}")
        value = str(raw)
        if len(value) > MAX_LABEL_VALUE or "\n" in value:
            raise MetricContractError(f"label {key!r} is not bounded: {value[:32]!r}")
        out[key] = value
    return out


def _key(labels: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(labels.items()))


def _check_value(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise MetricContractError(f"non-finite metric value: {value!r}")
    return number


@dataclass
class _Family:
    name: str
    kind: str
    help_text: str
    values: dict[tuple[tuple[str, str], ...], float] = field(default_factory=dict)


class MetricsRegistry:
    """Thread-safe counters, gauges, and rolling latencies."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._families: dict[str, _Family] = {}
        self._windows: dict[tuple[str, tuple[tuple[str, str], ...]], deque[float]] = {}
        self._sums: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._counts: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}

    # -- declaration and writes -----------------------------------------
    def declare(self, name: str, kind: str, help_text: str = "") -> None:
        _check_name(name)
        if kind not in {"counter", "gauge"}:
            raise MetricContractError(f"unsupported family kind: {kind!r}")
        with self._lock:
            family = self._families.get(name)
            if family is None:
                self._families[name] = _Family(name=name, kind=kind, help_text=help_text)
            elif help_text and not family.help_text:
                family.help_text = help_text

    def inc(
        self,
        name: str,
        labels: Mapping[str, str] | None = None,
        amount: float = 1.0,
        *,
        help_text: str = "",
    ) -> None:
        self.declare(name, "counter", help_text)
        checked = _check_labels(labels)
        amount_value = _check_value(amount)
        with self._lock:
            family = self._families[name]
            family.values[_key(checked)] = (
                family.values.get(_key(checked), 0.0) + amount_value
            )

    def set(
        self,
        name: str,
        value: float,
        labels: Mapping[str, str] | None = None,
        *,
        help_text: str = "",
    ) -> None:
        self.declare(name, "gauge", help_text)
        checked = _check_labels(labels)
        number = _check_value(value)
        with self._lock:
            self._families[name].values[_key(checked)] = number

    def declare_latency(
        self,
        name: str,
        labels: Mapping[str, str] | None = None,
        *,
        help_text: str = "",
    ) -> None:
        """Pre-declare a latency series with zeros so a cold scrape is complete.

        The count family stays 0, which tells "no samples yet" apart from a real
        0 ms p95 in any alert or dashboard query.
        """

        _check_name(name)
        checked = _check_labels(labels)
        with self._lock:
            self.declare(f"{name}_count_total", "counter", help_text or f"{name} samples.")
            self.declare(f"{name}_sum_ms_total", "counter", f"Cumulative {name} in ms.")
            for quantile in ("p50", "p95", "p99", "max"):
                self.declare(
                    f"{name}_{quantile}_ms", "gauge", f"{name} {quantile} in milliseconds."
                )
            key = _key(checked)
            for family_name in (
                f"{name}_count_total",
                f"{name}_sum_ms_total",
                f"{name}_p50_ms",
                f"{name}_p95_ms",
                f"{name}_p99_ms",
                f"{name}_max_ms",
            ):
                self._families[family_name].values.setdefault(key, 0.0)

    def percentiles(
        self, name: str, labels: Mapping[str, str] | None = None
    ) -> dict[str, float]:
        """Rolling p50/p95/p99 for one latency series; zeros when unseen."""

        checked = _check_labels(labels)
        key = (name, _key(checked))
        with self._lock:
            series = list(self._windows.get(key, ()))
        return _percentiles(series)

    def latencies_seen(
        self, name: str, labels: Mapping[str, str] | None = None
    ) -> bool:
        """Whether a latency series has at least one sample."""

        key = (name, _key(_check_labels(labels)))
        with self._lock:
            return bool(self._windows.get(key))

    def get(self, name: str, labels: Mapping[str, str] | None = None) -> float | None:
        checked = _check_labels(labels)
        with self._lock:
            family = self._families.get(name)
            if family is None:
                return None
            return family.values.get(_key(checked))

    def observe(
        self,
        name: str,
        value: float,
        labels: Mapping[str, str] | None = None,
        *,
        window: int = DEFAULT_WINDOW,
        help_text: str = "",
    ) -> None:
        """Record one latency sample in milliseconds for percentiles."""

        _check_name(name)
        if window < 2:
            raise MetricContractError("latency window must hold at least two samples")
        checked = _check_labels(labels)
        sample = _check_value(value)
        key = (name, _key(checked))
        with self._lock:
            series = self._windows.get(key)
            if series is None:
                series = deque(maxlen=window)
                self._windows[key] = series
            series.append(max(0.0, sample))
            self._sums[key] = self._sums.get(key, 0.0) + max(0.0, sample)
            self._counts[key] = self._counts.get(key, 0) + 1
            self.declare(f"{name}_count_total", "counter", help_text or f"{name} samples.")
            self.declare(f"{name}_sum_ms_total", "counter", f"Cumulative {name} in ms.")
            for quantile in ("p50", "p95", "p99", "max"):
                self.declare(
                    f"{name}_{quantile}_ms", "gauge", f"{name} {quantile} in milliseconds."
                )
            family = self._families[f"{name}_count_total"]
            family.values[_key(checked)] = float(self._counts[key])
            self._families[f"{name}_sum_ms_total"].values[_key(checked)] = round(
                self._sums[key], 3
            )
            percentiles = _percentiles(series)
            for quantile, number in percentiles.items():
                self._families[f"{name}_{quantile}_ms"].values[_key(checked)] = round(
                    number, 3
                )

    # -- reads -----------------------------------------------------------
    def family_names(self) -> list[str]:
        with self._lock:
            return sorted(self._families)

    def samples(self) -> list[tuple[str, dict[str, str], float]]:
        with self._lock:
            out: list[tuple[str, dict[str, str], float]] = []
            for name in sorted(self._families):
                family = self._families[name]
                for labels, value in sorted(family.values.items()):
                    out.append((name, dict(labels), value))
            return out

    def summary(self) -> dict[str, object]:
        """JSON view for the status endpoint."""

        with self._lock:
            families = {
                name: {
                    "type": family.kind,
                    "help": family.help_text,
                    "samples": [
                        {"labels": dict(labels), "value": value}
                        for labels, value in sorted(family.values.items())
                    ],
                }
                for name, family in sorted(self._families.items())
            }
            windows = {}
            for (name, labels), series in sorted(self._windows.items()):
                windows[f"{name}{_render_labels(dict(labels))}"] = {
                    **{key: round(value, 3) for key, value in _percentiles(series).items()},
                    "count": self._counts[(name, labels)],
                    "sum_ms": round(self._sums[(name, labels)], 3),
                }
        return {"families": families, "latencies": windows}

    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            for name in sorted(self._families):
                family = self._families[name]
                if family.help_text:
                    lines.append(f"# HELP {name} {_escape_help(family.help_text)}")
                lines.append(f"# TYPE {name} {family.kind}")
                for labels, value in sorted(family.values.items()):
                    lines.append(f"{name}{_render_labels(dict(labels))} {_number(value)}")
        return "\n".join(lines) + "\n" if lines else ""

    def reset(self) -> None:
        with self._lock:
            self._families.clear()
            self._windows.clear()
            self._sums.clear()
            self._counts.clear()


def _percentiles(series: Iterable[float]) -> dict[str, float]:
    values = sorted(series)
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "p50": _quantile(values, 0.50),
        "p95": _quantile(values, 0.95),
        "p99": _quantile(values, 0.99),
        "max": values[-1],
    }


def _quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(fraction * (len(values) - 1) + 0.5)))
    return values[index]


def _render_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    body = ",".join(
        f'{key}="{str(value).replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"'
        for key, value in sorted(labels.items())
    )
    return "{" + body + "}"


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _number(value: float) -> str:
    if not math.isfinite(value):
        raise MetricContractError(f"non-finite metric value: {value!r}")
    return str(int(value)) if float(value).is_integer() else f"{value:.3f}"


_GLOBAL = MetricsRegistry()


def global_registry() -> MetricsRegistry:
    """Process-wide registry. Tests may create their own registry instead."""

    return _GLOBAL
