"""Synchronous Python client for JX Cloud runtimes.

    from jxcloud_sdk import JXCloud

    with JXCloud("http://127.0.0.1:8310", api_key="jx_...") as client:
        for token in client.stream_chat("my-model", [{"role": "user", "content": "hi"}]):
            print(token, end="")
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import httpx

from .errors import JXCloudConnectionError, JXCloudError

__version__ = "0.1.0"

Message = Mapping[str, Any]
DEFAULT_BASE_URL = "http://127.0.0.1:8310"


def _error_from_response(response: httpx.Response) -> JXCloudError:
    message = ""
    code = None
    error_type = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or "")
            code = error.get("code")
            error_type = error.get("type")
    if not message:
        message = response.text.strip()[:500] or f"HTTP {response.status_code}"
    return JXCloudError(
        message,
        status_code=response.status_code,
        code=str(code) if code is not None else None,
        error_type=str(error_type) if error_type is not None else None,
    )


class JXCloud:
    """Client for one runtime or gateway endpoint.

    ``transport`` is injectable for tests; production use leaves it ``None``.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"accept": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> "JXCloud":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    # -- plumbing ---------------------------------------------------------

    def _request(self, method: str, path: str, json_body: Any | None = None) -> httpx.Response:
        try:
            response = self._client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise JXCloudConnectionError(str(exc)) from exc
        if response.status_code >= 400:
            raise _error_from_response(response)
        return response

    def _json(self, method: str, path: str, json_body: Any | None = None) -> dict[str, Any]:
        response = self._request(method, path, json_body)
        try:
            payload = response.json()
        except ValueError as exc:
            raise JXCloudError(f"expected JSON from {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise JXCloudError(f"expected a JSON object from {path}")
        return payload

    # -- runtime ----------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health")

    def models(self) -> list[dict[str, Any]]:
        payload = self._json("GET", "/v1/models")
        data = payload.get("data")
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    def download_model(self, model: str, revision: str | None = None) -> dict[str, Any]:
        """Prefetch weights into the runtime's model store."""
        body: dict[str, Any] = {"model": model}
        if revision is not None:
            body["revision"] = revision
        return self._json("POST", "/v1/models/download", body)

    def runtime(self) -> dict[str, Any]:
        return self._json("GET", "/v1/runtime")

    def metrics(self) -> dict[str, Any]:
        return self._json("GET", "/v1/metrics")

    # -- inference --------------------------------------------------------

    def chat(self, model: str, messages: Sequence[Message], **options: Any) -> dict[str, Any]:
        body = {"model": model, "messages": list(messages), **options}
        return self._json("POST", "/v1/chat/completions", body)

    def stream_chat_events(
        self, model: str, messages: Sequence[Message], **options: Any
    ) -> Iterator[dict[str, Any]]:
        """Yield raw stream chunks, stopping at ``[DONE]``.

        A chunk carrying an ``error`` object is raised as :class:`JXCloudError`.
        """
        body = {"model": model, "messages": list(messages), "stream": True, **options}
        response = self._request("POST", "/v1/chat/completions", body)
        try:
            for line in response.iter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    return
                if not payload:
                    continue
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                error = chunk.get("error")
                if isinstance(error, dict):
                    raise JXCloudError(
                        str(error.get("message") or "stream error"),
                        status_code=response.status_code,
                        code=str(error["code"]) if error.get("code") is not None else None,
                    )
                yield chunk
        finally:
            response.close()

    def stream_chat(
        self, model: str, messages: Sequence[Message], **options: Any
    ) -> Iterator[str]:
        """Yield only the assistant text deltas."""
        for chunk in self.stream_chat_events(model, messages, **options):
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
            content = delta.get("content") if isinstance(delta, dict) else None
            if content:
                yield str(content)

    def embeddings(self, model: str, input: Any, **options: Any) -> dict[str, Any]:
        body = {"model": model, "input": input, **options}
        return self._json("POST", "/v1/embeddings", body)

    # -- sessions ---------------------------------------------------------

    def sessions(self) -> list[dict[str, Any]]:
        payload = self._json("GET", "/v1/sessions")
        data = payload.get("data")
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    def create_session(self, model: str, engine: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model}
        if engine is not None:
            body["engine"] = engine
        return self._json("POST", "/v1/sessions", body)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        return self._json("DELETE", f"/v1/sessions/{session_id}")
