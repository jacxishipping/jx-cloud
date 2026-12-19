"""Streaming reverse proxy to the upstream runtime."""

from __future__ import annotations

from typing import AsyncIterator

import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse

from .config import GatewaySettings

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
# Never forwarded upstream: the gateway replaces credentials and addressing.
REQUEST_DROP = HOP_BY_HOP | {"host", "authorization", "content-length", "accept-encoding"}
# Response bodies are relayed as raw bytes, so content-encoding stays meaningful.
RESPONSE_DROP = HOP_BY_HOP


class UpstreamError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class Proxy:
    def __init__(self, settings: GatewaySettings, client: httpx.AsyncClient) -> None:
        self._settings = settings
        self._client = client

    def _upstream_url(self, path: str, query: str) -> str:
        url = f"{self._settings.upstream_url.rstrip('/')}/{path.lstrip('/')}"
        return f"{url}?{query}" if query else url

    async def forward(self, request: Request, path: str) -> StreamingResponse:
        body = await request.body()
        headers = {
            name: value
            for name, value in request.headers.items()
            if name.lower() not in REQUEST_DROP
        }
        if self._settings.upstream_api_key:
            headers["authorization"] = f"Bearer {self._settings.upstream_api_key}"
        timeout = httpx.Timeout(
            self._settings.upstream_timeout_seconds,
            connect=self._settings.connect_timeout_seconds,
        )
        upstream_request = self._client.build_request(
            request.method,
            self._upstream_url(path, request.url.query),
            headers=headers,
            content=body,
            timeout=timeout,
        )
        try:
            upstream = await self._client.send(upstream_request, stream=True)
        except httpx.TimeoutException as exc:
            raise UpstreamError(
                504, "upstream_timeout", f"Upstream runtime timed out: {exc.__class__.__name__}"
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                502, "upstream_unavailable", f"Upstream runtime is unreachable: {exc}"
            ) from exc

        response_headers = {
            name: value
            for name, value in upstream.headers.items()
            if name.lower() not in RESPONSE_DROP
        }
        return StreamingResponse(
            self._stream(upstream),
            status_code=upstream.status_code,
            headers=response_headers,
            background=None,
        )

    async def _stream(self, upstream: httpx.Response) -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
