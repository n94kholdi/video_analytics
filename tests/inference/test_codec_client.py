"""Wire codec and the remote gateway client."""

from __future__ import annotations

import numpy as np

from app.inference.client import HttpInferenceClient
from app.inference.codec import decode_frames, decode_payload, encode_payload, encode_frames
from app.inference.testing import fake_frames


def test_frame_codec_roundtrip_preserves_shape_dtype_and_pixels():
    frames = [np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3) for _ in range(2)]
    decoded = decode_frames(encode_frames(frames))
    assert len(decoded) == 2
    for original, restored in zip(frames, decoded):
        assert restored.shape == original.shape
        assert restored.dtype == original.dtype
        assert np.array_equal(restored, original)


def test_payload_codec_keeps_kwargs_json_safe():
    payload = {"frames": fake_frames(1), "kwargs": {"evaluate_per_fruit": True}}
    decoded = decode_payload(encode_payload(payload))
    assert decoded["kwargs"] == {"evaluate_per_fruit": True}
    assert decoded["frames"][0].shape == (8, 8, 3)


def test_client_reports_unreachable_gateway_without_raising():
    client = HttpInferenceClient("http://127.0.0.1:9", timeout_s=0.2)
    assert client.ready() is False
    assert client.status()["ready"] is False
