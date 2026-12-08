"""Decode backends for the ingest gateway.

Order of preference: NVDEC (FFmpeg CUDA) -> CPU FFmpeg/OpenCV -> synthetic
(gateway self-test and load tests only). The probe is a capability check plus an
optional real decode test, so a missing ``h264_cuvid`` cannot be reported as a
working NVDEC path.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable, Protocol
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

CHILD_ENV = dict(os.environ)
CHILD_ENV.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


class DecodeError(RuntimeError):
    """Raised when a decoder cannot be created or a frame cannot be read."""


class BackendUnavailable(DecodeError):
    """The requested backend is not installed on this host."""


@dataclass(frozen=True, slots=True)
class BackendReport:
    name: str
    available: bool
    reason: str
    detail: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "available": self.available,
            "reason": self.reason,
            "detail": self.detail,
        }


class Decoder(Protocol):
    backend: str
    width: int
    height: int
    errors: int

    def read(self) -> np.ndarray | None: ...

    def release(self) -> None: ...


def _run(args: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
        env=CHILD_ENV,
    )


def _ffmpeg_capabilities() -> tuple[bool, set[str], set[str], str]:
    binary = shutil.which("ffmpeg")
    if binary is None:
        return False, set(), set(), "ffmpeg not installed"
    try:
        version = _run([binary, "-version"])
        hwaccels = _run([binary, "-hide_banner", "-hwaccels"])
        decoders = _run([binary, "-hide_banner", "-decoders"])
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, set(), set(), f"ffmpeg probe failed: {exc}"
    if version.returncode != 0:
        return False, set(), set(), "ffmpeg -version failed"
    hw = {
        line.strip()
        for line in hwaccels.stdout.splitlines()
        if line.strip() and not line.startswith("Hardware")
    }
    dec = {
        tokens[1]
        for line in decoders.stdout.splitlines()
        if (tokens := line.split()) and len(tokens) > 1 and tokens[0].startswith("V")
    }
    return True, hw, dec, ""


def probe_backends(*, verify_nvdec: bool = True) -> dict[str, BackendReport]:
    """Cached capability report.

    ``verify_nvdec`` decodes one real H.264 frame through CUDA. A host can list
    the cuvid decoders and still fail at ``cuInit``; this probe reports the
    failure instead of advertising NVDEC.
    """

    return _probe_backends(verify_nvdec=verify_nvdec)


@lru_cache(maxsize=4)
def _probe_backends(*, verify_nvdec: bool = True) -> dict[str, BackendReport]:
    """Report which backends this host can actually use, with a reason."""

    ok, hwaccels, decoders, error = _ffmpeg_capabilities()
    nvdec_ok = ok and "cuda" in hwaccels and {"h264_cuvid", "hevc_cuvid"} <= decoders
    nvdec_reason = "available"
    if not ok:
        nvdec_reason = error
    elif "cuda" not in hwaccels:
        nvdec_reason = "ffmpeg has no cuda hwaccel"
    elif not {"h264_cuvid", "hevc_cuvid"} <= decoders:
        nvdec_reason = "ffmpeg has no h264_cuvid/hevc_cuvid decoder"
    if nvdec_ok and verify_nvdec:
        nvdec_ok, nvdec_reason = _verify_nvdec()
    return {
        "nvdec": BackendReport("nvdec", nvdec_ok, nvdec_reason),
        "cpu": BackendReport("cpu", True, "available", f"opencv {cv2.__version__}"),
        "synthetic": BackendReport("synthetic", True, "available"),
    }


def reset_probe_cache() -> None:
    _probe_backends.cache_clear()


def _verify_nvdec() -> tuple[bool, str]:
    """Decode one synthetic H.264 frame through CUDA; report the real failure."""

    probe = Path(tempfile.mkdtemp(prefix="ingest-nvdec-probe-")) / "probe.h264"
    try:
        encode = _run(
            [
                FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-f", "lavfi", "-i", "testsrc=size=320x240:rate=5",
                "-frames:v", "5", "-c:v", "libx264", "-f", "h264", str(probe),
            ],
            timeout=30.0,
        )
        if encode.returncode != 0:
            return False, "nvdec probe encode unavailable"
        result = _run(
            [
                FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-hwaccel", "cuda", "-i", str(probe),
                "-frames:v", "1", "-f", "null", "-",
            ],
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"nvdec probe failed: {exc}"
    finally:
        probe.unlink(missing_ok=True)
        probe.parent.rmdir()
    if result.returncode != 0:
        detail = (result.stderr or "no detail").strip().splitlines()[-3:]
        return False, f"cuda decode failed: {' '.join(detail)}"[:300]
    return True, "available"


def resolve_backend(requested: str, *, report: dict[str, BackendReport] | None = None) -> tuple[str, str | None]:
    """Pick a runnable backend. Returns (backend, fallback_reason)."""

    reports = report or probe_backends()
    requested = requested.strip().lower()
    if requested == "synthetic":
        return "synthetic", None
    if requested in {"nvdec", "auto"} and reports["nvdec"].available:
        return "nvdec", None
    if requested == "nvdec":
        return "cpu", f"nvdec_unavailable: {reports['nvdec'].reason}"
    if requested == "cpu":
        return "cpu", None
    return "cpu", f"nvdec_unavailable: {reports['nvdec'].reason}"


class Cv2Decoder:
    """CPU FFmpeg path through OpenCV. The measured fallback."""

    backend = "cpu"

    def __init__(
        self,
        stream_url: str,
        *,
        max_width: int | None = None,
        capture_factory: Callable[[str], cv2.VideoCapture] | None = None,
    ) -> None:
        self.stream_url = stream_url
        self.max_width = max_width
        self.errors = 0
        self.width = 0
        self.height = 0
        self._capture = (capture_factory or self._open)(stream_url)
        if not self._capture.isOpened():
            self._capture.release()
            raise DecodeError("could not open camera stream")

    @staticmethod
    def _open(url: str) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(url)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            self.errors += 1
            return None
        return self._scale(frame)

    def _scale(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        if self.max_width and width > self.max_width:
            target = (self.max_width, max(1, round(height * self.max_width / width)))
            frame = cv2.resize(frame, target, interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
        self.width, self.height = width, height
        return frame

    def release(self) -> None:
        self._capture.release()


class NvdecDecoder:
    """FFmpeg CUDA decode piped as raw BGR frames.

    ``-hwaccel cuda`` decodes on NVDEC and downloads each frame to system
    memory, where the ring buffer and the models already expect BGR.
    """

    backend = "nvdec"

    def __init__(
        self,
        stream_url: str,
        *,
        max_width: int | None = None,
        size: tuple[int, int] | None = None,
        rtsp_transport: str = "tcp",
    ) -> None:
        self.stream_url = stream_url
        self.errors = 0
        self.width, self.height = size or probe_stream_size(stream_url)
        if self.width <= 0 or self.height <= 0:
            raise DecodeError("ffprobe returned empty stream geometry")
        self._frame_bytes = 0
        filters = []
        if max_width and self.width > max_width:
            scaled = max_width - (max_width % 2)
            height = max(2, round(self.height * max_width / self.width))
            filters.append(f"scale={scaled}:{height - (height % 2)}")
            self.width, self.height = scaled, height - (height % 2)
        self._frame_bytes = self.width * self.height * 3
        args = [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-hwaccel", "cuda", "-rtsp_transport", rtsp_transport,
            "-i", stream_url, "-an", "-f", "rawvideo", "-pix_fmt", "bgr24",
        ]
        if filters:
            args.extend(["-vf", ",".join(filters)])
        args.append("pipe:1")
        self._stderr: tempfile._TemporaryFileWrapper[bytes] | None = (
            tempfile.NamedTemporaryFile(prefix="ingest-nvdec-", suffix=".log")
        )
        try:
            self._process: subprocess.Popen[bytes] | None = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                env=CHILD_ENV,
            )
        except OSError:
            self._stderr.close()
            self._stderr = None
            raise

    def error_detail(self) -> str:
        """Last decoder stderr lines. Empty when the pipe is healthy."""

        handle = self._stderr
        if handle is None:
            return ""
        try:
            handle.flush()
            handle.seek(0)
            text = handle.read().decode("utf-8", errors="replace").strip()
            return " ".join(text.splitlines()[-2:])[:300]
        except (OSError, ValueError):
            return ""

    def read(self) -> np.ndarray | None:
        process = self._process
        if process is None or process.stdout is None or process.poll() is not None:
            self.errors += 1
            return None
        try:
            payload = process.stdout.read(self._frame_bytes)
        except (OSError, ValueError):
            self.errors += 1
            return None
        if not payload or len(payload) != self._frame_bytes:
            self.errors += 1
            return None
        return np.frombuffer(payload, dtype=np.uint8).reshape(
            self.height, self.width, 3
        )

    def release(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdout is not None:
            try:
                process.stdout.close()
            except OSError:
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3.0)
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None


class SyntheticDecoder:
    """Deterministic frame generator for self-test and load measurement.

    It is not a camera. ``/status`` and every report label it ``synthetic`` so a
    simulated number can never be presented as a target-server benchmark.
    """

    backend = "synthetic"

    def __init__(
        self,
        stream_url: str,
        *,
        width: int = 640,
        height: int = 360,
        fail_rate: float = 0.0,
        fail_every: int = 0,
        seed: int = 0,
        _rand: Callable[[], float] | None = None,
    ) -> None:
        parsed = urlparse(stream_url)
        query = parse_qs(parsed.query)
        self.width = int(query.get("width", [width])[0])
        self.height = int(query.get("height", [height])[0])
        self.fail_rate = float(query.get("fail_rate", [fail_rate])[0])
        self.fail_every = int(query.get("fail_every", [fail_every])[0])
        self.errors = 0
        self._frame = 0
        self._seed = seed
        import random

        self._random = random.Random(seed)
        self._rand = _rand or self._random.random

    def read(self) -> np.ndarray | None:
        self._reads = getattr(self, "_reads", 0) + 1
        if self.fail_every > 0 and self._reads % self.fail_every == 0:
            self.errors += 1
            return None
        if self.fail_rate > 0 and self._rand() < self.fail_rate:
            self.errors += 1
            return None
        self._frame += 1
        value = (self._frame * 7 + self._seed) % 256
        frame = np.full((self.height, self.width, 3), value, dtype=np.uint8)
        frame[:, ::16] = 255
        return frame

    def release(self) -> None:
        return


def probe_stream_size(stream_url: str, *, timeout: float = 10.0) -> tuple[int, int]:
    """Ask ffprobe for the decoded frame size of a stream or file."""

    if shutil.which("ffprobe") is None:
        raise BackendUnavailable("ffprobe not installed; cannot size an NVDEC pipe")
    try:
        result = _run(
            [
                FFPROBE, "-hide_banner", "-loglevel", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json", stream_url,
            ],
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise DecodeError(f"ffprobe failed: {exc}") from exc
    if result.returncode != 0:
        raise DecodeError(f"ffprobe failed: {result.stderr.strip()[:200]}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise DecodeError("ffprobe returned no video geometry") from exc


def open_decoder(
    stream_url: str,
    *,
    backend: str = "auto",
    max_width: int | None = None,
    size: tuple[int, int] | None = None,
    report: dict[str, BackendReport] | None = None,
) -> tuple[Decoder, str | None]:
    """Create a decoder for ``stream_url``. Returns (decoder, fallback_reason)."""

    if stream_url.startswith("synthetic://"):
        return SyntheticDecoder(stream_url), None
    chosen, fallback = resolve_backend(backend, report=report)
    if chosen == "nvdec":
        try:
            return NvdecDecoder(stream_url, max_width=max_width, size=size), fallback
        except (DecodeError, OSError, subprocess.SubprocessError) as exc:
            fallback = f"nvdec_failed: {exc}"
            chosen = "cpu"
    if chosen == "cpu":
        return Cv2Decoder(stream_url, max_width=max_width), fallback
    return SyntheticDecoder(stream_url), fallback
