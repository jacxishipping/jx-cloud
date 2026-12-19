"""Runtime service: ties one inference engine to sessions and metrics.

The service is synchronous and thread-safe; the HTTP layer runs its calls in a
worker thread. One model is loaded at a time in this release, and the runtime
state machine plus the session registry record exactly what happened.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict
from typing import Any, Iterator

from .. import __version__
from ..hardware import HardwareProfile, detect_hardware, summarize
from ..metrics import MetricsCollector
from ..providers import detect_providers
from ..session import InvalidTransition, RuntimeState, Session, SessionManager, TRANSITIONS
from ..engines.base import (
    EngineCapabilities,
    EngineUnavailable,
    GenerationChunk,
    GenerationParams,
    GenerationResult,
    InferenceEngine,
    LoadedModelInfo,
)
from ..engines.transformers_engine import TransformersEngine


class RuntimeNotReady(RuntimeError):
    def __init__(self, state: RuntimeState) -> None:
        super().__init__(f"runtime is {state.value}, not ready to serve inference")
        self.state = state


class ModelMismatch(RuntimeError):
    pass


class RuntimeService:
    def __init__(
        self,
        engine: InferenceEngine | None = None,
        *,
        sessions: SessionManager | None = None,
        hardware: HardwareProfile | None = None,
    ) -> None:
        self._engine = engine if engine is not None else TransformersEngine()
        self._sessions = sessions if sessions is not None else SessionManager()
        self._metrics = MetricsCollector()
        self._hardware = hardware
        self._state = RuntimeState.DISCONNECTED
        self._active_session: Session | None = None
        self._lock = threading.RLock()
        self._active_requests = 0
        self._started_at = time.time()
        self._engine_config: dict[str, Any] = {}

    # -- state ---------------------------------------------------------
    @property
    def state(self) -> RuntimeState:
        with self._lock:
            return self._state

    @property
    def engine(self) -> InferenceEngine:
        return self._engine

    def _transition(
        self, target: RuntimeState, *, session: Session | None = None, error: str | None = None
    ) -> None:
        with self._lock:
            if target not in TRANSITIONS[self._state]:
                raise InvalidTransition(self._state, target)
            self._state = target
            if session is not None:
                current = session.state
                for step in self._path(current, target):
                    self._sessions.transition(session.id, step, error if step is target else None)
            elif self._active_session is not None:
                current = self._active_session.state
                for step in self._path(current, target):
                    self._sessions.transition(
                        self._active_session.id, step, error if step is target else None
                    )

    @staticmethod
    def _path(current: RuntimeState, target: RuntimeState) -> list[RuntimeState]:
        """Shortest path through the transition graph (for bookkeeping)."""
        if current is target:
            return []
        frontier: list[list[RuntimeState]] = [[current]]
        seen = {current}
        while frontier:
            path = frontier.pop(0)
            for candidate in TRANSITIONS[path[-1]]:
                if candidate is target:
                    return path[1:] + [candidate]
                if candidate not in seen:
                    seen.add(candidate)
                    frontier.append(path + [candidate])
        return [target]

    def _connect_and_initialize(self) -> None:
        if self._state in (RuntimeState.DISCONNECTED, RuntimeState.STOPPED, RuntimeState.FAILED):
            self._transition(RuntimeState.CONNECTING)
        if self._state is RuntimeState.CONNECTING:
            self._transition(RuntimeState.INITIALIZING)
        if self._state is RuntimeState.INITIALIZING:
            try:
                self._engine.initialize(self._engine_config)
            except Exception as exc:
                self._transition(RuntimeState.FAILED, error=str(exc))
                raise

    def initialize(self, config: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._state in (RuntimeState.READY, RuntimeState.BUSY):
                return
            self._engine_config = dict(config or {})
            self._connect_and_initialize()

    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo:
        with self._lock:
            if self._state in (RuntimeState.READY, RuntimeState.BUSY, RuntimeState.DEGRADED):
                self.unload_model()
            self._connect_and_initialize()
            session = self._sessions.create(model_ref, self._engine.name)
            self._active_session = session
            self._transition(RuntimeState.LOADING_MODEL, session=session)
            try:
                info = self._engine.load_model(
                    model_ref,
                    revision=revision,
                    quantization=quantization,
                    context_length=context_length,
                )
            except Exception as exc:
                self._transition(RuntimeState.FAILED, session=session, error=str(exc))
                raise
            session.model = info.id
            self._transition(RuntimeState.READY, session=session)
            return info

    def unload_model(self) -> None:
        with self._lock:
            if self._state in (RuntimeState.DISCONNECTED, RuntimeState.STOPPED):
                return
            if self._state is not RuntimeState.STOPPING:
                self._transition(RuntimeState.STOPPING)
            try:
                self._engine.unload_model()
            finally:
                session = self._active_session
                self._active_session = None
                self._transition(RuntimeState.STOPPED, session=session)
                if session is not None:
                    self._sessions.delete(session.id)

    def shutdown(self) -> None:
        try:
            self.unload_model()
        finally:
            self._engine.shutdown()

    # -- request bookkeeping -------------------------------------------
    def _enter_request(self) -> None:
        with self._lock:
            if self._state not in (RuntimeState.READY, RuntimeState.BUSY):
                raise RuntimeNotReady(self._state)
            self._active_requests += 1
            if self._active_requests == 1 and self._state is RuntimeState.READY:
                self._transition(RuntimeState.BUSY)

    def _exit_request(self) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0 and self._state is RuntimeState.BUSY:
                self._transition(RuntimeState.READY)

    def ensure_ready(self) -> None:
        """Fail before a streaming response starts, not in the middle of it."""
        with self._lock:
            if self._state not in (RuntimeState.READY, RuntimeState.BUSY):
                raise RuntimeNotReady(self._state)

    # -- inference -----------------------------------------------------
    def chat(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult:
        self._enter_request()
        started = time.perf_counter()
        self._metrics.request_started()
        try:
            result = self._engine.generate(messages, params)
        except Exception:
            self._metrics.request_finished(
                duration_seconds=time.perf_counter() - started, failed=True
            )
            raise
        else:
            self._metrics.request_finished(
                duration_seconds=time.perf_counter() - started,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
            return result
        finally:
            self._exit_request()

    def stream_chat(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        self._enter_request()
        started = time.perf_counter()
        first_token_at: float | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        failed = False
        self._metrics.request_started()
        try:
            for chunk in self._engine.stream_generate(messages, params):
                if first_token_at is None and chunk.delta:
                    first_token_at = time.perf_counter()
                if chunk.prompt_tokens is not None:
                    prompt_tokens = chunk.prompt_tokens
                if chunk.completion_tokens is not None:
                    completion_tokens = chunk.completion_tokens
                yield chunk
        except Exception:
            failed = True
            raise
        finally:
            finished = time.perf_counter()
            self._metrics.request_finished(
                duration_seconds=finished - started,
                ttft_seconds=(first_token_at - started) if first_token_at is not None else None,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                failed=failed,
            )
            self._exit_request()

    def embed(self, inputs: list[str]) -> list[list[float]]:
        self._enter_request()
        try:
            return self._engine.embed(inputs)
        finally:
            self._exit_request()

    # -- introspection -------------------------------------------------
    def hardware(self) -> HardwareProfile:
        with self._lock:
            if self._hardware is None:
                self._hardware = detect_hardware()
            return self._hardware

    def model_info(self) -> LoadedModelInfo | None:
        return self._engine.get_model_info()

    def capabilities(self) -> EngineCapabilities:
        return self._engine.capabilities

    def sessions(self) -> list[dict[str, object]]:
        return [session.to_dict() for session in self._sessions.list()]

    def active_session(self) -> dict[str, object] | None:
        session = self._active_session
        return session.to_dict() if session is not None else None

    def create_session(self, model: str, engine: str | None = None) -> dict[str, object]:
        if engine is not None and engine != self._engine.name:
            raise ModelMismatch(
                f"engine {engine!r} is not the loaded engine ({self._engine.name!r})"
            )
        info = self.model_info()
        if info is None:
            info = self.load_model(model)
        elif info.id != model:
            raise ModelMismatch(
                f"model {model!r} is not loaded; only {info.id!r} is served in this release"
            )
        if self._active_session is None:
            raise RuntimeNotReady(self._state)
        return self._active_session.to_dict()

    def delete_session(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        if session is None:
            return False
        if self._active_session is not None and self._active_session.id == session_id:
            self.unload_model()
            return True
        return self._sessions.delete(session_id)

    def metrics(self) -> dict[str, object]:
        snapshot = self._metrics.snapshot()
        snapshot["engine"] = self._engine.get_runtime_metrics()
        return snapshot

    def runtime_snapshot(self) -> dict[str, object]:
        info = self.model_info()
        capabilities = asdict(self.capabilities())
        return {
            "service": "jx-cloud-runtime",
            "version": __version__,
            "state": self.state.value,
            "engine": self._engine.name,
            "capabilities": capabilities,
            "model": {
                "id": info.id,
                "context_length": info.context_length,
                "quantization": info.quantization,
                "dtype": info.dtype,
                "parameter_count": info.parameter_count,
                "extra": info.extra,
            }
            if info
            else None,
            "hardware": summarize(self.hardware()),
            "providers": [info.to_dict() for info in detect_providers()],
            "active_session": self.active_session(),
            "sessions": self.sessions(),
            "uptime_seconds": round(time.time() - self._started_at, 3),
        }
