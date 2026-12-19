"""Gateway proxy behavior against an in-process mock upstream."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from jxcloud_gateway.app import create_gateway_app
from jxcloud_gateway.config import GatewaySettings
from jxcloud_gateway.rate_limit import RateLimiter


class _Chunks(httpx.AsyncByteStream):
    """MockTransport responses with in-memory content are already consumed;
    a real async stream keeps the proxy's streaming path under test."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        for chunk in self._chunks:
            yield chunk


def _upstream_response(
    chunks: list[bytes],
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(status_code, stream=_Chunks(chunks), headers=headers)


def _json_response(payload: Any, status_code: int = 200) -> httpx.Response:
    return _upstream_response(
        [json.dumps(payload).encode()],
        status_code=status_code,
        headers={"content-type": "application/json"},
    )


def _app(settings: GatewaySettings, handler):  # type: ignore[no-untyped-def]
    return create_gateway_app(settings, transport=httpx.MockTransport(handler))


def test_health_is_public(settings: GatewaySettings) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("health must not hit upstream")

    with TestClient(_app(settings, handler)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "jx-cloud-gateway"


def test_authentication_is_required(settings: GatewaySettings, auth: dict[str, str]) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({"ok": True})

    with TestClient(_app(settings, handler)) as client:
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer jx_wrong"}).status_code
            == 401
        )
        assert client.get("/v1/models", headers=auth).status_code == 200


def test_requests_are_forwarded_with_credentials_replaced(
    settings: GatewaySettings, auth: dict[str, str]
) -> None:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({"object": "list", "data": []})

    with TestClient(_app(settings, handler)) as client:
        response = client.get("/v1/models?limit=5", headers={**auth, "X-Trace": "abc"})

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}
    forwarded = seen[0]
    assert forwarded.method == "GET"
    assert str(forwarded.url) == "http://runtime.test:8321/v1/models?limit=5"
    assert forwarded.headers["authorization"] == "Bearer upstream-secret"
    assert forwarded.headers["x-trace"] == "abc"
    assert "jx_" + "b" * 40 not in str(forwarded.headers)


def test_request_bodies_are_forwarded(
    settings: GatewaySettings, auth: dict[str, str]
) -> None:
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({"id": "chatcmpl-1"})

    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(_app(settings, handler)) as client:
        response = client.post("/v1/chat/completions", json=payload, headers=auth)

    assert response.json() == {"id": "chatcmpl-1"}
    assert json.loads(seen[0].content) == payload


def test_streaming_bodies_pass_through_unchanged(
    settings: GatewaySettings, auth: dict[str, str]
) -> None:
    sse = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        b"data: [DONE]\n\n"
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return _upstream_response(
            [sse[:40], sse[40:]], headers={"content-type": "text/event-stream"}
        )

    with TestClient(_app(settings, handler)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": []},
            headers=auth,
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == sse


def test_upstream_errors_are_relayed(
    settings: GatewaySettings, auth: dict[str, str]
) -> None:
    envelope = {"error": {"message": "model not found", "type": "invalid_request_error"}}

    async def handler(request: httpx.Request) -> httpx.Response:
        return _json_response(envelope, status_code=404)

    with TestClient(_app(settings, handler)) as client:
        response = client.post("/v1/chat/completions", json={}, headers=auth)

    assert response.status_code == 404
    assert response.json() == envelope


@pytest.mark.parametrize(
    ("exc", "status_code", "code"),
    [
        (httpx.ConnectError("connection refused"), 502, "upstream_unavailable"),
        (httpx.ReadTimeout("timed out"), 504, "upstream_timeout"),
    ],
)
def test_unreachable_upstream_is_reported(
    settings: GatewaySettings,
    auth: dict[str, str],
    exc: Exception,
    status_code: int,
    code: str,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    with TestClient(_app(settings, handler)) as client:
        response = client.get("/v1/models", headers=auth)

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code


def test_rate_limit_returns_429_with_retry_after(
    settings: GatewaySettings, auth: dict[str, str]
) -> None:
    limited = GatewaySettings(
        upstream_url=settings.upstream_url,
        api_keys=settings.api_keys,
        upstream_api_key=settings.upstream_api_key,
        rate_limit_per_minute=2,
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        return _json_response({})

    with TestClient(_app(limited, handler)) as client:
        assert client.get("/v1/models", headers=auth).status_code == 200
        assert client.get("/v1/models", headers=auth).status_code == 200
        response = client.get("/v1/models", headers=auth)

    assert response.status_code == 429
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert int(response.headers["retry-after"]) >= 1


def test_token_bucket_refills_over_time() -> None:
    now = [0.0]
    limiter = RateLimiter(60, clock=lambda: now[0])  # one token per second
    results: list[bool] = []
    for _ in range(61):
        results.append(limiter.allow("key")[0])
    assert results.count(True) == 60
    now[0] = 1.0
    assert limiter.allow("key") == (True, 0.0)
    allowed, retry_after = limiter.allow("key")
    assert not allowed
    assert 0 < retry_after <= 1.0
