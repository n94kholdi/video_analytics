"""Decode backends: honest probe, measured CPU fallback, no silent NVDEC claim."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ingest.decode import (
    BackendReport,
    Cv2Decoder,
    DecodeError,
    NvdecDecoder,
    SyntheticDecoder,
    open_decoder,
    probe_backends,
    resolve_backend,
)


@pytest.fixture(scope="module")
def sample_video(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ingest") / "sample.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    for index in range(10):
        writer.write(np.full((90, 160, 3), index * 20, dtype=np.uint8))
    writer.release()
    assert path.exists()
    return path


def test_probe_reports_every_backend_with_a_reason() -> None:
    report = probe_backends()
    assert set(report) == {"nvdec", "cpu", "synthetic"}
    for backend in report.values():
        assert backend.reason
    assert report["cpu"].available is True
    assert report["synthetic"].available is True
    if not report["nvdec"].available:
        assert "no" in report["nvdec"].reason or "failed" in report["nvdec"].reason


def test_unavailable_nvdec_falls_back_to_cpu_with_a_reason() -> None:
    report = {
        "nvdec": BackendReport("nvdec", False, "ffmpeg has no h264_cuvid decoder"),
        "cpu": BackendReport("cpu", True, "available"),
        "synthetic": BackendReport("synthetic", True, "available"),
    }
    backend, reason = resolve_backend("nvdec", report=report)
    assert backend == "cpu"
    assert reason and "nvdec_unavailable" in reason
    auto_backend, auto_reason = resolve_backend("auto", report=report)
    assert auto_backend == "cpu"
    assert auto_reason and "nvdec_unavailable" in auto_reason


def test_available_nvdec_is_selected_by_auto() -> None:
    report = {
        "nvdec": BackendReport("nvdec", True, "available"),
        "cpu": BackendReport("cpu", True, "available"),
        "synthetic": BackendReport("synthetic", True, "available"),
    }
    assert resolve_backend("auto", report=report) == ("nvdec", None)
    assert resolve_backend("nvdec", report=report) == ("nvdec", None)


def test_cpu_decoder_reads_real_frames(sample_video: Path) -> None:
    decoder = Cv2Decoder(str(sample_video), max_width=80)
    try:
        frame = decoder.read()
        assert frame is not None
        assert frame.shape[:2] == (45, 80)
        assert decoder.backend == "cpu"
    finally:
        decoder.release()


def test_cpu_decoder_counts_decode_errors(sample_video: Path) -> None:
    decoder = Cv2Decoder(str(sample_video))
    try:
        for _ in range(30):
            decoder.read()
        assert decoder.errors >= 1
    finally:
        decoder.release()


def test_cpu_decoder_rejects_a_bad_source() -> None:
    with pytest.raises(DecodeError):
        Cv2Decoder("rtsp://127.0.0.1:1/none")


def test_synthetic_decoder_uses_query_geometry_and_failures() -> None:
    decoder = SyntheticDecoder("synthetic://cam?width=64&height=32&fail_rate=1.0")
    assert decoder.read() is None
    assert decoder.errors == 1
    assert decoder.width == 64 and decoder.height == 32
    ok = SyntheticDecoder("synthetic://cam?width=64&height=32")
    frame = ok.read()
    assert frame is not None and frame.shape == (32, 64, 3)


def test_open_decoder_returns_synthetic_for_synthetic_url() -> None:
    decoder, reason = open_decoder("synthetic://cam?width=32&height=16")
    assert decoder.backend == "synthetic"
    assert reason is None


def test_open_decoder_never_silently_claims_nvdec(sample_video: Path) -> None:
    decoder, reason = open_decoder(str(sample_video), backend="nvdec")
    report = probe_backends()
    try:
        if report["nvdec"].available:
            assert decoder.backend == "nvdec"
        else:
            assert decoder.backend == "cpu"
            assert reason and "nvdec_unavailable" in reason
    finally:
        decoder.release()


@pytest.mark.skipif(
    not probe_backends()["nvdec"].available, reason="NVDEC not available on this host"
)
def test_nvdec_decoder_sizes_the_pipe(sample_video: Path) -> None:
    decoder = NvdecDecoder(str(sample_video), size=(160, 90))
    try:
        frame = decoder.read()
        assert frame is not None
    finally:
        decoder.release()
