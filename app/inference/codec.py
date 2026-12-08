"""Frame codec for the inference gateway (S6).

Frames cross the process boundary as raw bytes plus shape and dtype, never as a
pickled object, so the wire format stays explicit and versionable.
"""

from __future__ import annotations

import base64
from typing import Any, Mapping

import numpy as np

CODEC_VERSION = "1"


def encode_frames(frames: list[np.ndarray]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for frame in frames:
        array = np.ascontiguousarray(frame)
        encoded.append(
            {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "data": base64.b64encode(array.tobytes()).decode("ascii"),
            }
        )
    return encoded


def decode_frames(items: list[Mapping[str, Any]]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for item in items:
        array = np.frombuffer(
            base64.b64decode(str(item["data"])), dtype=np.dtype(str(item["dtype"]))
        )
        frames.append(array.reshape(tuple(int(value) for value in item["shape"])).copy())
    return frames


def encode_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Encode only the ``frames`` key; the rest must already be JSON-safe."""

    encoded = {key: value for key, value in payload.items() if key != "frames"}
    frames = payload.get("frames")
    if frames:
        encoded["frames"] = encode_frames(list(frames))
    return encoded


def decode_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    decoded = {key: value for key, value in payload.items() if key != "frames"}
    frames = payload.get("frames")
    if frames:
        decoded["frames"] = decode_frames(list(frames))
    return decoded
