#!/usr/bin/env python3
"""Measure the ingest gateway at a given stream count.

Two modes:

* ``synthetic`` — N in-process streams with no network. It measures the gateway
  itself (threads, ring memory, frame age, drop policy). It is NOT a camera
  benchmark and the report says so.
* ``rtsp`` — N real RTSP URLs already published to MediaMTX (or any RTSP
  server). This measures decode cost, reconnect behaviour, and descriptor use.

Usage:
    python scripts/load/stream_400_test.py --streams 400 --duration 600
    python scripts/load/stream_400_test.py --mode rtsp \
        --rtsp-urls /tmp/urls.txt --streams 8 --duration 300
"""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.ingest.config import IngestSettings  # noqa: E402
from app.ingest.gateway import FrameGateway  # noqa: E402
from app.ingest.tap import LocalFrameTap  # noqa: E402


def _proc_status() -> dict[str, int]:
    status = Path("/proc/self/status").read_text()
    values: dict[str, int] = {}
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "Threads"}:
            values[key] = int(value.strip().split()[0])
    try:
        values["fds"] = len(os.listdir("/proc/self/fd"))
    except OSError:
        values["fds"] = -1
    return values


def _cpu_seconds() -> float:
    fields = Path("/proc/self/stat").read_text().split()
    ticks = os.sysconf("SC_CLK_TCK")
    return (int(fields[13]) + int(fields[14])) / ticks


def _read_urls(path: Path, limit: int) -> list[str]:
    urls = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    return urls[:limit]


def build_urls(args) -> list[str]:
    if args.mode == "rtsp":
        if args.rtsp_urls:
            urls = _read_urls(Path(args.rtsp_urls), args.streams)
            if len(urls) < args.streams:
                raise SystemExit(
                    f"only {len(urls)} rtsp urls for --streams {args.streams}"
                )
            return urls
        base = args.rtsp_base.rstrip("/")
        return [f"{base}/{args.rtsp_prefix}{index + 1}" for index in range(args.streams)]
    if args.streams == 0:
        raise SystemExit("--streams must be > 0")
    return [
        f"synthetic://stream{index + 1}?width={args.width}&height={args.height}"
        for index in range(args.streams)
    ]


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, default=400)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--mode", choices=("synthetic", "rtsp"), default="synthetic")
    parser.add_argument("--rtsp-base", default="rtsp://127.0.0.1:8554")
    parser.add_argument("--rtsp-prefix", default="cam")
    parser.add_argument("--rtsp-urls", default=None)
    parser.add_argument("--width", type=int, default=640, help="synthetic frame width")
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--ring-bytes-per-camera", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--ring-total-bytes", type=int, default=2 * 1024 * 1024 * 1024)
    parser.add_argument("--out", default=None, help="write JSON result here")
    parser.add_argument("--histogram-out", default=None, help="write age histogram CSV")
    parser.add_argument("--bin-ms", type=float, default=25.0)
    args = parser.parse_args()

    overrides = {
        "VIDEO_ANALYTICS_INGEST_ENABLED": "true",
        "VIDEO_ANALYTICS_INGEST_FPS": str(args.fps),
        "VIDEO_ANALYTICS_INGEST_RING_BYTES_PER_CAMERA": str(args.ring_bytes_per_camera),
        "VIDEO_ANALYTICS_INGEST_RING_TOTAL_BYTES": str(args.ring_total_bytes),
    }
    settings = IngestSettings.from_environ(overrides)
    gateway = FrameGateway(settings)
    urls = build_urls(args)

    before = _proc_status()
    cpu_before = _cpu_seconds()
    refused: list[dict[str, object]] = []
    admitted = 0
    for url in urls:
        try:
            gateway.register(url)
            admitted += 1
        except Exception as exc:  # noqa: BLE001 - record the refusal, continue
            refused.append({"url": url, "error": str(exc)})
    gateway.start()

    tap = LocalFrameTap(gateway)
    cameras = [camera["camera_id"] for camera in gateway.cameras()]
    peak = {"rss_kb": before.get("VmRSS", 0), "fds": before.get("fds", 0), "threads": before.get("Threads", 0)}
    age_max = 0.0
    delivered = 0
    rss_series: list[float] = []
    ages: list[float] = []
    started = monotonic()
    sample = max(0.05, args.sample_interval)
    try:
        while monotonic() - started < args.duration:
            for camera_id in cameras:
                current = tap.latest(camera_id, max_age_ms=settings.light_ttl_ms)
                if current is None:
                    continue
                delivered += 1
                age_max = max(age_max, current[0].age_ms)
            status = _proc_status()
            rss_series.append(round(status.get("VmRSS", 0) / 1024, 1))
            peak["rss_kb"] = max(peak["rss_kb"], status.get("VmRSS", 0))
            peak["fds"] = max(peak["fds"], status.get("fds", 0))
            peak["threads"] = max(peak["threads"], status.get("Threads", 0))
            sleep(sample)
    finally:
        snapshot = gateway.status()
        ages = gateway.metrics.age.values()
        gateway.stop()
    histogram = _histogram(ages, args.bin_ms)

    after = _proc_status()
    cpu_used = max(0.0, _cpu_seconds() - cpu_before)
    elapsed = max(0.001, monotonic() - started)
    age = snapshot["frame_age_ms"]
    open_circuits = [camera for camera in snapshot["cameras"] if camera["state"] == "open"]
    stable = bool(
        admitted
        and not refused
        and not open_circuits
        and age.get("p95", 0.0) < settings.light_ttl_ms
    )
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "synthetic": args.mode == "synthetic",
        "measured_on": {
            "host": os.uname().nodename,
            "cpu_count": os.cpu_count(),
            "gpu": _gpu_name(),
            "python": sys.version.split()[0],
        },
        "streams_requested": args.streams,
        "streams_admitted": admitted,
        "refused": refused,
        "fps_target": args.fps,
        "duration_seconds": round(monotonic() - started, 3),
        "deliveries": delivered,
        "frames_decoded": snapshot["counters"]["frames_decoded"],
        "effective_decode_fps": round(
            snapshot["counters"]["frames_decoded"]
            / max(0.001, monotonic() - started),
            2,
        ),
        "decode_errors": snapshot["counters"]["decode_errors"],
        "reconnects": snapshot["counters"]["reconnects"],
        "dropped_frames": snapshot["counters"]["frames_dropped"],
        "open_circuits": len(open_circuits),
        "frame_age_ms": age,
        "frame_age_histogram": histogram,
        "rss_series_mb": _downsample(rss_series, 120),
        "max_observed_age_ms": round(age_max, 3),
        "light_ttl_ms": settings.light_ttl_ms,
        "ring": snapshot["ring"],
        "decode": snapshot["decode"],
        "cpu": {
            "seconds_used": round(cpu_used, 2),
            "cores_equivalent": round(cpu_used / elapsed, 3),
            "cpu_seconds_per_stream_second": round(
                cpu_used / elapsed / max(1, admitted), 6
            ),
            "host_cores": os.cpu_count(),
            "usable_cores_at_80_percent": round((os.cpu_count() or 1) * 0.8, 1),
        },
        "process": {
            "rss_mb_peak": round(peak["rss_kb"] / 1024, 1),
            "rss_mb_after": round(after.get("VmRSS", 0) / 1024, 1),
            "fds_before": before.get("fds", 0),
            "fds_peak": peak["fds"],
            "fds_after": after.get("fds", 0),
            "threads_before": before.get("Threads", 0),
            "threads_peak": peak["threads"],
            "threads_after": after.get("Threads", 0),
        },
        "verdict": "stable" if stable else "limits_recorded",
        "notes": [
            "Synthetic streams measure gateway scaffolding, not network or camera decode."
            if args.mode == "synthetic"
            else "Measured against a real RTSP publisher on this host.",
            "Frame age is measured from ring write to consumer read on the monotonic clock.",
        ],
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    if args.histogram_out:
        rows = ["bucket_start_ms,bucket_end_ms,count"]
        rows.extend(
            f"{item['start_ms']},{item['end_ms']},{item['count']}" for item in histogram
        )
        Path(args.histogram_out).write_text("\n".join(rows) + "\n")
    return 0 if result["verdict"] == "stable" else 2


def _histogram(ages: list[float], bin_ms: float) -> list[dict[str, float]]:
    width = max(1.0, bin_ms)
    limit = 20
    buckets: list[int] = [0] * limit
    overflow = 0
    for age in ages:
        index = int(age // width)
        if index >= limit:
            overflow += 1
        else:
            buckets[index] += 1
    rows = [
        {"start_ms": round(index * width, 3), "end_ms": round((index + 1) * width, 3), "count": count}
        for index, count in enumerate(buckets)
    ]
    rows.append({"start_ms": round(limit * width, 3), "end_ms": -1.0, "count": overflow})
    return rows


def _downsample(values: list[float], limit: int) -> list[float]:
    if len(values) <= limit:
        return values
    step = len(values) / limit
    return [values[min(len(values) - 1, int(index * step))] for index in range(limit)]


def _gpu_name() -> str:
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "unknown"
    except Exception:  # noqa: BLE001 - report absence, not a crash
        return "unavailable"


if __name__ == "__main__":
    raise SystemExit(main())
