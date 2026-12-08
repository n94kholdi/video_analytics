"""GPU telemetry via ``nvidia-smi`` with an honest unavailable state.

The target host has two RTX PRO 6000D cards; the local bench does not. A missing
binary is not an error: it renders ``video_gpu_probe_available 0`` so an alert
can tell "no data" from "GPU idle".
"""

from __future__ import annotations

from dataclasses import dataclass
import subprocess
from threading import Lock
from time import monotonic
from typing import Callable, Sequence

_QUERY = (
    "index,utilization.gpu,memory.used,memory.total,temperature.gpu,"
    "power.draw,clocks_throttle_reasons.active"
)


@dataclass(frozen=True, slots=True)
class GpuReading:
    index: int
    utilization_ratio: float
    vram_used_mb: float
    vram_total_mb: float
    temperature_c: float
    power_watts: float
    throttled: bool

    @property
    def vram_ratio(self) -> float:
        return 0.0 if self.vram_total_mb <= 0 else self.vram_used_mb / self.vram_total_mb


def parse_query_output(text: str) -> list[GpuReading]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` output."""

    readings: list[GpuReading] = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 7:
            continue
        try:
            readings.append(
                GpuReading(
                    index=int(float(cells[0])),
                    utilization_ratio=max(0.0, min(1.0, float(cells[1]) / 100.0)),
                    vram_used_mb=max(0.0, float(cells[2])),
                    vram_total_mb=max(0.0, float(cells[3])),
                    temperature_c=float(cells[4]),
                    power_watts=_number_or_zero(cells[5]),
                    throttled=_throttled(cells[6]),
                )
            )
        except ValueError:
            continue
    return readings


def _number_or_zero(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return 0.0


def _throttled(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered in {"", "not active", "0x0", "0x0000000000000000", "[n/a]"}:
        return False
    return True


def run_nvidia_smi(timeout: float = 2.0) -> list[GpuReading]:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or "nvidia-smi failed")
    return parse_query_output(result.stdout)


class GpuProbe:
    """Cached sampler. Errors are counted, never raised into a request path."""

    def __init__(
        self,
        *,
        interval_seconds: float = 5.0,
        runner: Callable[[], Sequence[GpuReading]] = run_nvidia_smi,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.interval_seconds = interval_seconds
        self._runner = runner
        self._clock = clock
        self._lock = Lock()
        self._readings: list[GpuReading] = []
        self._sampled_at: float | None = None
        self._errors = 0
        self._last_error: str | None = None

    def sample(self) -> list[GpuReading]:
        with self._lock:
            now = self._clock()
            if self._sampled_at is not None and now - self._sampled_at < self.interval_seconds:
                return list(self._readings)
            try:
                self._readings = list(self._runner())
                self._last_error = None
            except Exception as exc:  # noqa: BLE001 - telemetry must not break serving
                self._errors += 1
                self._last_error = str(exc)
                self._readings = []
            self._sampled_at = now
            return list(self._readings)

    def summary(self) -> dict[str, object]:
        readings = self.sample()
        return {
            "available": bool(readings),
            "errors_total": self._errors,
            "last_error": self._last_error,
            "gpus": [
                {
                    "index": item.index,
                    "utilization_ratio": round(item.utilization_ratio, 4),
                    "vram_used_mb": item.vram_used_mb,
                    "vram_total_mb": item.vram_total_mb,
                    "vram_ratio": round(item.vram_ratio, 4),
                    "temperature_c": item.temperature_c,
                    "power_watts": item.power_watts,
                    "throttled": item.throttled,
                }
                for item in readings
            ],
        }

    def render_prometheus(self) -> str:
        readings = self.sample()
        lines = [
            "# HELP video_gpu_probe_available Whether nvidia-smi returned data.",
            "# TYPE video_gpu_probe_available gauge",
            f"video_gpu_probe_available {1 if readings else 0}",
            "# HELP video_gpu_probe_errors_total Failed nvidia-smi probes.",
            "# TYPE video_gpu_probe_errors_total counter",
            f"video_gpu_probe_errors_total {self._errors}",
            "# HELP video_gpu_utilization_ratio GPU utilization in [0, 1].",
            "# TYPE video_gpu_utilization_ratio gauge",
            "# HELP video_gpu_vram_used_mb VRAM used in MiB.",
            "# TYPE video_gpu_vram_used_mb gauge",
            "# HELP video_gpu_vram_total_mb VRAM total in MiB.",
            "# TYPE video_gpu_vram_total_mb gauge",
            "# HELP video_gpu_vram_ratio VRAM used divided by total.",
            "# TYPE video_gpu_vram_ratio gauge",
            "# HELP video_gpu_temperature_celsius GPU temperature.",
            "# TYPE video_gpu_temperature_celsius gauge",
            "# HELP video_gpu_power_watts GPU board power draw.",
            "# TYPE video_gpu_power_watts gauge",
            "# HELP video_gpu_throttled Whether nvidia-smi reports an active throttle reason.",
            "# TYPE video_gpu_throttled gauge",
        ]
        for item in readings:
            label = f'{{gpu="{item.index}"}}'
            lines.append(f"video_gpu_utilization_ratio{label} {item.utilization_ratio:.4f}")
            lines.append(f"video_gpu_vram_used_mb{label} {item.vram_used_mb:.0f}")
            lines.append(f"video_gpu_vram_total_mb{label} {item.vram_total_mb:.0f}")
            lines.append(f"video_gpu_vram_ratio{label} {item.vram_ratio:.4f}")
            lines.append(f"video_gpu_temperature_celsius{label} {item.temperature_c:.0f}")
            lines.append(f"video_gpu_power_watts{label} {item.power_watts:.0f}")
            lines.append(f"video_gpu_throttled{label} {1 if item.throttled else 0}")
        return "\n".join(lines) + "\n"
