#!/usr/bin/env python3
"""Reconnect and leak test for the ingest gateway.

Kills a live stream on a schedule and measures descriptors, threads, RSS, and
VRAM before and after. ``--mode synthetic`` uses a self-failing stream and
checks the state machine and memory; ``--mode rtsp`` kills a real publisher so
the socket, decoder pipe, and reconnect path are exercised for real.

Usage:
    python scripts/load/stream_reconnect_test.py --kill-stream-every 30
    python scripts/load/stream_reconnect_test.py --mode rtsp --streams 3 --duration 120
"""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.ingest.config import IngestSettings  # noqa: E402
from app.ingest.gateway import FrameGateway  # noqa: E402
from app.ingest.tap import LocalFrameTap  # noqa: E402

PUBLISHER = (
    "ffmpeg -hide_banner -loglevel error -re "
    "-f lavfi -i testsrc2=size=640x360:rate=25 "
    "-c:v libx264 -preset ultrafast -tune zerolatency -g 25 "
    "-f rtsp -rtsp_transport tcp {url}"
)


def _status() -> dict[str, int]:
    values: dict[str, int] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "Threads"}:
            values[key] = int(value.strip().split()[0])
    try:
        values["fds"] = len(os.listdir("/proc/self/fd"))
    except OSError:
        values["fds"] = -1
    return values


def _vram_used_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        line = out.stdout.strip().splitlines()[0]
        return int(line)
    except Exception:  # noqa: BLE001 - VRAM is optional evidence
        return None


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "rtsp"), default="synthetic")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--kill-stream-every", type=float, default=30.0)
    parser.add_argument("--restart-delay", type=float, default=2.0)
    parser.add_argument("--rtsp-base", default="rtsp://127.0.0.1:8554")
    parser.add_argument("--rtsp-prefix", default="reconnect")
    parser.add_argument("--publisher-cmd", default=PUBLISHER)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    settings = IngestSettings.from_environ(
        {
            "VIDEO_ANALYTICS_INGEST_ENABLED": "true",
            "VIDEO_ANALYTICS_INGEST_FPS": str(args.fps),
            "VIDEO_ANALYTICS_INGEST_RECONNECT_SECONDS": "0.2",
            "VIDEO_ANALYTICS_INGEST_RECONNECT_MAX_SECONDS": "2.0",
        }
    )
    gateway = FrameGateway(settings)
    publishers: dict[int, subprocess.Popen[bytes]] = {}
    urls: list[str] = []
    if args.mode == "rtsp":
        for index in range(args.streams):
            url = f"{args.rtsp_base.rstrip('/')}/{args.rtsp_prefix}{index + 1}"
            urls.append(url)
            publishers[index] = _spawn(args.publisher_cmd, url)
        sleep(2.0)
    else:
        urls = [
            f"synthetic://reconnect{index + 1}?width=640&height=360&fail_every=40"
            for index in range(args.streams)
        ]

    for url in urls:
        gateway.register(url)
    before = _status()
    vram_before = _vram_used_mb()
    gateway.start()
    tap = LocalFrameTap(gateway)
    cameras = [camera["camera_id"] for camera in gateway.cameras()]

    kills = 0
    restarts = 0
    next_kill = monotonic() + args.kill_stream_every
    started = monotonic()
    peak = dict(before)
    recovered: dict[str, int] = {camera_id: 0 for camera_id in cameras}
    try:
        while monotonic() - started < args.duration:
            for camera_id in cameras:
                if tap.latest(camera_id) is not None:
                    recovered[camera_id] = recovered.get(camera_id, 0) + 1
            current = _status()
            for key in ("VmRSS", "Threads", "fds"):
                peak[key] = max(peak.get(key, 0), current.get(key, 0))
            if monotonic() >= next_kill:
                next_kill = monotonic() + max(1.0, args.kill_stream_every)
                if args.mode == "rtsp":
                    index = kills % max(1, args.streams)
                    process = publishers.get(index)
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
                        kills += 1
                        sleep(args.restart_delay)
                        publishers[index] = _spawn(args.publisher_cmd, urls[index])
                        restarts += 1
                else:
                    kills += 1
            sleep(0.2)
    finally:
        snapshot = gateway.status()
        gateway.stop()
        for process in publishers.values():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    after = _status()
    vram_after = _vram_used_mb()
    ring_used_mb = int(snapshot["ring"]["used_bytes"]) / (1024 * 1024)
    growth_mb = (after.get("VmRSS", 0) - before.get("VmRSS", 0)) / 1024
    unexplained_mb = growth_mb - ring_used_mb
    fd_delta = after.get("fds", 0) - before.get("fds", 0)
    thread_delta = after.get("Threads", 0) - before.get("Threads", 0)
    vram_delta = (
        None if vram_before is None or vram_after is None else vram_after - vram_before
    )
    leak_free = bool(
        fd_delta <= 2
        and thread_delta <= 2
        and unexplained_mb < 150
        and (vram_delta is None or vram_delta <= 100)
        and all(count > 0 for count in recovered.values())
    )
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "synthetic": args.mode == "synthetic",
        "streams": args.streams,
        "duration_seconds": round(monotonic() - started, 3),
        "kill_stream_every_seconds": args.kill_stream_every,
        "kills": kills,
        "restarts": restarts,
        "decode_errors": snapshot["counters"]["decode_errors"],
        "reconnects": snapshot["counters"]["reconnects"],
        "frames_after_reconnect": recovered,
        "state_counts": _state_counts(snapshot["cameras"]),
        "process": {
            "rss_mb_before": round(before.get("VmRSS", 0) / 1024, 1),
            "rss_mb_peak": round(peak.get("VmRSS", 0) / 1024, 1),
            "rss_mb_after": round(after.get("VmRSS", 0) / 1024, 1),
            "rss_growth_mb": round(growth_mb, 1),
            "ring_used_mb": round(ring_used_mb, 1),
            "unexplained_growth_mb": round(unexplained_mb, 1),
            "fds_before": before.get("fds", 0),
            "fds_peak": peak.get("fds", 0),
            "fds_after": after.get("fds", 0),
            "fd_delta": fd_delta,
            "threads_before": before.get("Threads", 0),
            "threads_peak": peak.get("Threads", 0),
            "threads_after": after.get("Threads", 0),
            "thread_delta": thread_delta,
        },
        "vram": {
            "before_mb": vram_before,
            "after_mb": vram_after,
            "delta_mb": vram_delta,
        },
        "verdict": "leak_free" if leak_free else "leak_suspected",
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0 if leak_free else 2


def _spawn(template: str, url: str) -> subprocess.Popen[bytes]:
    command = template.format(url=url)
    return subprocess.Popen(
        shlex.split(command),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=dict(os.environ),
    )


def _state_counts(cameras: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for camera in cameras:
        state = str(camera.get("state", "unknown"))
        counts[state] = counts.get(state, 0) + 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
