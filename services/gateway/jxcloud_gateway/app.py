"""FastAPI application for the JX Cloud gateway."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import GatewaySettings
from .proxy import Proxy, UpstreamError
from .rate_limit import RateLimiter
from .security import hash_api_key


def error_body(code: str, message: str, error_type: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": error_type, "param": None, "code": code}}


def _error(status_code: int, code: str, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=error_body(code, message, error_type))


def create_gateway_app(
    settings: GatewaySettings, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        http_client = httpx.AsyncClient(transport=transport)
        app.state.http = http_client
        app.state.proxy = Proxy(settings, http_client)
        try:
            yield
        finally:
            await http_client.aclose()

    app = FastAPI(title="JX Cloud Gateway", version="0.1.0", lifespan=lifespan)
    app.state.limiter = limiter

    async def authenticate(request: Request) -> str | None:
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        key = token.strip() if scheme.lower() == "bearer" else ""
        if settings.api_keys:
            if not key or not settings.api_keys.verify(key):
                raise StarletteHTTPException(
                    status_code=401,
                    detail='Missing or invalid API key. Send it as "Authorization: Bearer <key>".',
                    headers={"WWW-Authenticate": "Bearer"},
                )
        elif not settings.allow_unauthenticated:
            raise StarletteHTTPException(status_code=401, detail="Gateway requires authentication.")
        return key or None

    @app.middleware("http")
    async def body_limit(request: Request, call_next):  # type: ignore[no-untyped-def]
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_bytes:
            return _error(
                413,
                "request_too_large",
                f"Request body exceeds {settings.max_request_bytes} bytes.",
                "invalid_request_error",
            )
        return await call_next(request)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "service": "jx-cloud-gateway", "upstream": settings.upstream_url}

    async def rate_limited(key: str | None = Depends(authenticate)) -> None:
        identity = hash_api_key(key) if key else "anonymous"
        allowed, retry_after = limiter.allow(identity)
        if not allowed:
            raise StarletteHTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Retry in {retry_after:.1f}s.",
                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
            )

    @app.api_route(
        "/v1/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        dependencies=[Depends(authenticate), Depends(rate_limited)],
    )
    async def proxy_v1(request: Request, path: str):  # type: ignore[no-untyped-def]
        return await request.app.state.proxy.forward(request, f"v1/{path}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        error_type = "authentication_error" if exc.status_code == 401 else "invalid_request_error"
        if exc.status_code == 429:
            error_type = "rate_limit_error"
        elif exc.status_code == 404:
            error_type = "not_found_error"
        response = _error(exc.status_code, f"http_{exc.status_code}", str(exc.detail), error_type)
        for name, value in (exc.headers or {}).items():
            response.headers[name] = value
        return response

    @app.exception_handler(UpstreamError)
    async def upstream_error(request: Request, exc: UpstreamError) -> JSONResponse:
        return _error(exc.status_code, exc.code, exc.message, "upstream_error")

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(400, "invalid_request", str(exc), "invalid_request_error")

    return app
