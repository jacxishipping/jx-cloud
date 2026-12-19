"""OpenAI-compatible FastAPI application for the runtime."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from ..config import ConfigurationError, Settings
from ..engines import get_engine_class
from ..engines.base import (
    EngineUnavailable,
    GenerationChunk,
    GenerationParams,
    UnsupportedFeature,
)
from ..model_store import DownloadError, DownloadUnavailable, download_model
from ..session import InvalidTransition
from .schemas import (
    ChatCompletionRequest,
    CompletionRequest,
    EmbeddingRequest,
    ModelDownloadRequest,
    SessionCreateRequest,
    chat_completion_chunk,
    chat_completion_response,
    error_body,
    new_id,
)
from .service import ModelMismatch, RuntimeNotReady, RuntimeService

logger = logging.getLogger("jxcloud_runtime.server")


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.param = param
        self.code = code


def _error_response(
    status_code: int,
    message: str,
    *,
    error_type: str,
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=error_body(message, error_type=error_type, param=param, code=code),
    )


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _generation_params(request: ChatCompletionRequest) -> GenerationParams:
    return GenerationParams(
        temperature=request.temperature,
        top_p=request.top_p,
        max_tokens=request.token_limit or 256,
        stop=tuple(request.stops),
    )


def _messages(request: ChatCompletionRequest) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in request.messages]


async def _sse_chat(
    service: RuntimeService, request: ChatCompletionRequest
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    sentinel = object()

    def produce() -> None:
        try:
            for chunk in service.stream_chat(_messages(request), _generation_params(request)):
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consumer
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, sentinel)

    threading.Thread(target=produce, name="jxcloud-generation", daemon=True).start()
    chunk_id = new_id("chatcmpl")
    yield _sse(chat_completion_chunk(chunk_id=chunk_id, model=request.model, delta={"role": "assistant"}))
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    while True:
        item = await queue.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            logger.exception("streaming generation failed", exc_info=item)
            yield _sse(
                error_body(
                    f"generation failed: {item}",
                    error_type="server_error",
                    code="generation_failed",
                )
            )
            break
        chunk: GenerationChunk = item
        if chunk.prompt_tokens is not None:
            prompt_tokens = chunk.prompt_tokens
        if chunk.completion_tokens is not None:
            completion_tokens = chunk.completion_tokens
        if chunk.finish_reason:
            finish_reason = chunk.finish_reason
        if chunk.delta or chunk.finish_reason:
            yield _sse(
                chat_completion_chunk(
                    chunk_id=chunk_id,
                    model=request.model,
                    delta={"content": chunk.delta} if chunk.delta else {},
                    finish_reason=chunk.finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    usage_reported=chunk.finish_reason is not None,
                )
            )
    if finish_reason is None:
        finish_reason = "stop"
        yield _sse(
            chat_completion_chunk(
                chunk_id=chunk_id,
                model=request.model,
                delta={},
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                usage_reported=prompt_tokens is not None and completion_tokens is not None,
            )
        )
    yield "data: [DONE]\n\n"


def create_app(settings: Settings, service: RuntimeService | None = None) -> FastAPI:
    if service is not None:
        runtime = service
    else:
        try:
            engine = get_engine_class(settings.engine)()
        except KeyError as exc:
            raise ConfigurationError(
                f"unknown engine {settings.engine!r}; configure JXCLOUD_ENGINE with one of the "
                "installed engine adapters"
            ) from exc
        runtime = RuntimeService(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        model_ref = settings.model or settings.model_path
        if model_ref:
            try:
                await asyncio.to_thread(
                    runtime.load_model,
                    model_ref,
                    context_length=settings.context_length,
                )
            except Exception:
                logger.exception("failed to load model %s at startup", model_ref)
        yield
        try:
            await asyncio.to_thread(runtime.shutdown)
        except Exception:
            logger.exception("error during runtime shutdown")

    app = FastAPI(
        title="JX Cloud Runtime",
        version=__version__,
        description="OpenAI-compatible inference runtime for JX Cloud",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = runtime

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if settings.allow_unauthenticated:
            return
        if not authorization or not authorization.lower().startswith("bearer "):
            raise ApiError(
                401,
                "missing bearer token",
                error_type="authentication_error",
                code="missing_api_key",
            )
        token = authorization.split(" ", 1)[1].strip()
        if not settings.api_keys.verify(token):
            raise ApiError(
                401,
                "invalid API key",
                error_type="authentication_error",
                code="invalid_api_key",
            )

    @app.middleware("http")
    async def limit_body(request: Request, call_next: Any) -> Any:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_bytes:
            return _error_response(
                413,
                "request body too large",
                error_type="invalid_request_error",
                code="request_too_large",
            )
        return await call_next(request)

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        return _error_response(
            exc.status_code, exc.message, error_type=exc.error_type, param=exc.param, code=exc.code
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {"loc": (), "msg": "invalid request"}
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        message = f"{location}: {first.get('msg')}" if location else str(first.get("msg"))
        return _error_response(
            400, message, error_type="invalid_request_error", param=location or None, code="invalid_request"
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(
            exc.status_code,
            str(exc.detail),
            error_type="not_found_error" if exc.status_code == 404 else "invalid_request_error",
        )

    @app.exception_handler(UnsupportedFeature)
    async def unsupported_handler(request: Request, exc: UnsupportedFeature) -> JSONResponse:
        return _error_response(
            400, str(exc), error_type="invalid_request_error", code="unsupported_feature"
        )

    @app.exception_handler(EngineUnavailable)
    async def engine_handler(request: Request, exc: EngineUnavailable) -> JSONResponse:
        return _error_response(
            503, str(exc), error_type="service_unavailable", code="engine_unavailable"
        )

    @app.exception_handler(RuntimeNotReady)
    async def not_ready_handler(request: Request, exc: RuntimeNotReady) -> JSONResponse:
        return _error_response(
            503, str(exc), error_type="service_unavailable", code="runtime_not_ready"
        )

    @app.exception_handler(ModelMismatch)
    async def mismatch_handler(request: Request, exc: ModelMismatch) -> JSONResponse:
        return _error_response(409, str(exc), error_type="invalid_request_error", code="model_mismatch")

    @app.exception_handler(InvalidTransition)
    async def transition_handler(request: Request, exc: InvalidTransition) -> JSONResponse:
        return _error_response(409, str(exc), error_type="invalid_request_error", code="invalid_state")

    @app.exception_handler(Exception)
    async def unexpected_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled runtime error")
        return _error_response(
            500, "internal runtime error", error_type="server_error", code="internal_error"
        )

    @app.get("/health")
    async def liveness() -> dict[str, str]:
        return {"status": "ok", "service": "jx-cloud-runtime", "version": __version__}

    api = APIRouter(prefix="/v1", dependencies=[Depends(require_auth)])

    @api.get("/health")
    async def readiness() -> dict[str, Any]:
        state = runtime.state.value
        ready = runtime.state.value in ("READY", "BUSY")
        return {
            "status": "ok" if ready else "degraded",
            "state": state,
            "engine": runtime.engine.name,
            "model": runtime.model_info().id if runtime.model_info() else None,
        }

    @api.get("/models")
    async def list_models() -> dict[str, Any]:
        info = runtime.model_info()
        data: list[dict[str, Any]] = []
        if info is not None:
            data.append(
                {
                    "id": info.id,
                    "object": "model",
                    "owned_by": "jx-cloud",
                    "created": 0,
                    "context_length": info.context_length,
                }
            )
        return {"object": "list", "data": data}

    @api.post("/models/download")
    async def prefetch_model(request: ModelDownloadRequest) -> dict[str, Any]:
        # No request timeout: fetching a large model legitimately takes a long
        # time, and the blocking work runs in a worker thread.
        try:
            result = await asyncio.to_thread(
                download_model,
                request.model,
                revision=request.revision,
                cache_dir=settings.model_dir,
            )
        except DownloadUnavailable as exc:
            raise ApiError(
                503,
                str(exc),
                error_type="service_unavailable",
                code="download_unavailable",
            ) from exc
        except DownloadError as exc:
            raise ApiError(400, str(exc), code="download_failed") from exc
        return result.to_dict()

    @api.get("/models/{model_id:path}")
    async def get_model(model_id: str) -> dict[str, Any]:
        info = runtime.model_info()
        if info is None or info.id != model_id:
            raise ApiError(404, f"model {model_id!r} is not loaded", error_type="not_found_error")
        return {
            "id": info.id,
            "object": "model",
            "owned_by": "jx-cloud",
            "created": 0,
            "context_length": info.context_length,
        }

    @api.post("/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        problems = request.unsupported_features()
        if problems:
            raise ApiError(400, "; ".join(problems), code="unsupported_feature")
        if request.stream:
            runtime.ensure_ready()
            return StreamingResponse(
                _sse_chat(runtime, request),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            )
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(runtime.chat, _messages(request), _generation_params(request)),
                timeout=settings.request_timeout_seconds,
            )
        except TimeoutError as exc:
            raise ApiError(504, "generation timed out", error_type="server_error", code="timeout") from exc
        return chat_completion_response(
            model=request.model,
            text=result.text,
            finish_reason=result.finish_reason,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            usage_reported=result.usage_reported,
        )

    @api.post("/completions")
    async def completions(request: CompletionRequest) -> Any:
        raise ApiError(
            501,
            "the legacy completions endpoint is not implemented; use /v1/chat/completions",
            error_type="invalid_request_error",
            code="not_implemented",
        )

    @api.post("/embeddings")
    async def embeddings(request: EmbeddingRequest) -> dict[str, Any]:
        inputs = [request.input] if isinstance(request.input, str) else list(request.input)
        if not inputs or any(not item for item in inputs):
            raise ApiError(400, "input must not be empty", param="input")
        vectors = await asyncio.to_thread(runtime.embed, inputs)
        # No usage block: the engine does not report token counts for
        # embeddings, and zeros would look like a measurement.
        return {
            "object": "list",
            "model": request.model,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
        }

    @api.get("/runtime")
    async def runtime_info() -> dict[str, Any]:
        return runtime.runtime_snapshot()

    @api.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return runtime.metrics()

    @api.get("/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"object": "list", "data": runtime.sessions()}

    @api.post("/sessions")
    async def create_session(request: SessionCreateRequest) -> dict[str, Any]:
        session = await asyncio.to_thread(runtime.create_session, request.model, request.engine)
        return session

    @api.delete("/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        deleted = await asyncio.to_thread(runtime.delete_session, session_id)
        if not deleted:
            raise ApiError(404, f"session {session_id!r} not found", error_type="not_found_error")
        return {"deleted": True, "id": session_id}

    app.include_router(api)
    return app
