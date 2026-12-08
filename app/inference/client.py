"""HTTP client for the inference gateway (S6).

The light service holds no VLM weights. It sends frames to the heavy service and
never unloads a model on the other side.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Mapping

from app.inference.codec import encode_payload


class InferenceClientError(RuntimeError):
    """The gateway refused the job or is unreachable."""


class InferenceClientTimeout(InferenceClientError):
    """The gateway did not answer before the deadline."""


class HttpInferenceClient:
    def __init__(self, base_url: str, *, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        timeout: float = 2.0,
    ) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 504:
                raise InferenceClientTimeout(detail) from exc
            raise InferenceClientError(f"HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise InferenceClientTimeout(str(exc)) from exc
        except urllib.error.URLError as exc:
            raise InferenceClientError(f"gateway unreachable: {exc.reason}") from exc
        except ValueError as exc:
            raise InferenceClientError(f"invalid gateway response: {exc}") from exc

    def infer(
        self,
        task: str,
        op: str,
        payload: Mapping[str, Any],
        *,
        deadline_ms: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "task": task,
            "op": op,
            "payload": encode_payload(payload),
        }
        if deadline_ms is not None:
            body["deadline_ms"] = deadline_ms
        timeout = (
            self.timeout_s if deadline_ms is None else max(1.0, deadline_ms / 1000.0 + 5.0)
        )
        answer = self._request("POST", "/v1/infer", body=body, timeout=timeout)
        return dict(answer.get("data") or {})

    def ready(self) -> bool:
        try:
            return bool(self._request("GET", "/readyz").get("ready"))
        except InferenceClientError:
            return False

    def status(self) -> dict[str, Any]:
        try:
            return dict(self._request("GET", "/status").get("data") or {})
        except InferenceClientError as exc:
            return {"ready": False, "error": str(exc)}
