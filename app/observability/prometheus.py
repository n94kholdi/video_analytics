"""Prometheus text-format parsing and validation (S8).

The dashboard, the chaos scripts, and the tests all need to read the same
exposition the endpoint serves. Keeping one parser here means the tests fail on
a malformed scrape instead of on a hand-written expectation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping

METRIC_NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
LABEL_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_METRIC_TYPES = frozenset({"counter", "gauge", "histogram", "summary", "untyped"})
_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{.*\})?\s+(?P<value>\S+)(?:\s+\S+)?$")


class PrometheusParseError(ValueError):
    """Raised when a scrape body cannot be parsed."""


@dataclass(frozen=True, slots=True)
class Sample:
    """One parsed series sample."""

    name: str
    labels: Mapping[str, str] = field(default_factory=dict)
    value: float = 0.0
    metric_type: str | None = None
    help_text: str | None = None

    @property
    def key(self) -> tuple[str, tuple[tuple[str, str], ...]]:
        return self.name, tuple(sorted(self.labels.items()))


def parse(text: str) -> list[Sample]:
    """Parse Prometheus text exposition into samples.

    Blank lines and ``#`` comments are skipped. A sample inherits the most
    recent ``# TYPE`` and ``# HELP`` for its metric family.
    """

    samples: list[Sample] = []
    types: dict[str, str] = {}
    helps: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            _parse_comment(line, number, types, helps)
            continue
        match = _LINE.match(line)
        if match is None:
            raise PrometheusParseError(f"line {number}: unrecognized sample {line!r}")
        name = match.group("name")
        labels = _parse_labels(match.group("labels"), number) if match.group("labels") else {}
        try:
            value = float(match.group("value"))
        except ValueError as exc:
            raise PrometheusParseError(f"line {number}: bad value {match.group('value')!r}") from exc
        samples.append(
            Sample(
                name=name,
                labels=labels,
                value=value,
                metric_type=types.get(name),
                help_text=helps.get(name),
            )
        )
    return samples


def _parse_comment(
    line: str, number: int, types: dict[str, str], helps: dict[str, str]
) -> None:
    parts = line.split(None, 3)
    if len(parts) < 2 or parts[0] != "#":
        return
    keyword = parts[1]
    if keyword not in {"HELP", "TYPE"}:
        return
    if len(parts) < 3:
        raise PrometheusParseError(f"line {number}: {keyword} needs a metric name")
    name = parts[2]
    if not METRIC_NAME.match(name):
        raise PrometheusParseError(f"line {number}: bad metric name {name!r}")
    if keyword == "TYPE":
        kind = parts[3].strip() if len(parts) > 3 else ""
        if kind not in _METRIC_TYPES:
            raise PrometheusParseError(f"line {number}: bad metric type {kind!r}")
        types[name] = kind
    else:
        helps[name] = parts[3].strip() if len(parts) > 3 else ""


def _parse_labels(block: str, number: int) -> dict[str, str]:
    inner = block.strip()[1:-1].strip()
    labels: dict[str, str] = {}
    index = 0
    while index < len(inner):
        while index < len(inner) and inner[index] in " ,":
            index += 1
        if index >= len(inner):
            break
        equals = inner.find("=", index)
        if equals == -1:
            raise PrometheusParseError(f"line {number}: label without '='")
        name = inner[index:equals].strip()
        if not LABEL_NAME.match(name):
            raise PrometheusParseError(f"line {number}: bad label name {name!r}")
        if equals + 1 >= len(inner) or inner[equals + 1] != '"':
            raise PrometheusParseError(f"line {number}: label {name!r} needs a quoted value")
        value, index = _read_quoted(inner, equals + 2, number)
        if name in labels:
            raise PrometheusParseError(f"line {number}: duplicate label {name!r}")
        labels[name] = value
    return labels


def _read_quoted(text: str, start: int, number: int) -> tuple[str, int]:
    out: list[str] = []
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            if index + 1 >= len(text):
                break
            escape = text[index + 1]
            out.append({"n": "\n", "\\": "\\", '"': '"'}.get(escape, escape))
            index += 2
            continue
        if char == '"':
            return "".join(out), index + 1
        out.append(char)
        index += 1
    raise PrometheusParseError(f"line {number}: unterminated label value")


def validate(samples: Iterable[Sample]) -> list[str]:
    """Return contract problems. An empty list means the scrape is usable."""

    problems: list[str] = []
    seen: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    for sample in samples:
        if not METRIC_NAME.match(sample.name):
            problems.append(f"bad metric name: {sample.name!r}")
            continue
        if sample.key in seen:
            problems.append(f"duplicate series: {sample.name}{_render_labels(sample.labels)}")
        seen.add(sample.key)
        if math.isnan(sample.value):
            problems.append(f"NaN value: {sample.name}")
        if not any(key in sample.labels for key in ("quantile",)) and sample.metric_type is None:
            problems.append(f"missing TYPE: {sample.name}")
    return problems


def scalar(samples: Iterable[Sample], name: str, **labels: str) -> float | None:
    """Look up one sample by name and exact label subset."""

    for sample in samples:
        if sample.name != name:
            continue
        if all(sample.labels.get(key) == value for key, value in labels.items()):
            return sample.value
    return None


def _render_labels(labels: Mapping[str, str]) -> str:
    if not labels:
        return ""
    body = ",".join(f'{key}="{value}"' for key, value in sorted(labels.items()))
    return "{" + body + "}"
