"""Runtime state machine and session registry.

The first release serves one loaded model; the registry still models sessions
individually so multi-model routing can be added without changing the API.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class RuntimeState(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    INITIALIZING = "INITIALIZING"
    DOWNLOADING = "DOWNLOADING"
    LOADING_MODEL = "LOADING_MODEL"
    READY = "READY"
    BUSY = "BUSY"
    DEGRADED = "DEGRADED"
    RECONNECTING = "RECONNECTING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


TRANSITIONS: dict[RuntimeState, frozenset[RuntimeState]] = {
    RuntimeState.DISCONNECTED: frozenset({RuntimeState.CONNECTING, RuntimeState.FAILED}),
    RuntimeState.CONNECTING: frozenset(
        {RuntimeState.INITIALIZING, RuntimeState.RECONNECTING, RuntimeState.FAILED, RuntimeState.DISCONNECTED}
    ),
    RuntimeState.INITIALIZING: frozenset(
        {RuntimeState.DOWNLOADING, RuntimeState.LOADING_MODEL, RuntimeState.FAILED, RuntimeState.STOPPING}
    ),
    RuntimeState.DOWNLOADING: frozenset(
        {RuntimeState.LOADING_MODEL, RuntimeState.FAILED, RuntimeState.STOPPING}
    ),
    RuntimeState.LOADING_MODEL: frozenset({RuntimeState.READY, RuntimeState.FAILED, RuntimeState.STOPPING}),
    RuntimeState.READY: frozenset(
        {RuntimeState.BUSY, RuntimeState.DEGRADED, RuntimeState.RECONNECTING, RuntimeState.STOPPING}
    ),
    RuntimeState.BUSY: frozenset(
        {RuntimeState.READY, RuntimeState.DEGRADED, RuntimeState.RECONNECTING, RuntimeState.STOPPING}
    ),
    RuntimeState.DEGRADED: frozenset(
        {RuntimeState.READY, RuntimeState.RECONNECTING, RuntimeState.STOPPING, RuntimeState.FAILED}
    ),
    RuntimeState.RECONNECTING: frozenset(
        {RuntimeState.READY, RuntimeState.DEGRADED, RuntimeState.FAILED, RuntimeState.STOPPING}
    ),
    RuntimeState.STOPPING: frozenset({RuntimeState.STOPPED, RuntimeState.FAILED}),
    RuntimeState.STOPPED: frozenset({RuntimeState.CONNECTING}),
    RuntimeState.FAILED: frozenset({RuntimeState.CONNECTING, RuntimeState.STOPPING, RuntimeState.STOPPED}),
}


class InvalidTransition(RuntimeError):
    def __init__(self, current: RuntimeState, target: RuntimeState) -> None:
        super().__init__(f"cannot move from {current.value} to {target.value}")
        self.current = current
        self.target = target


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    id: str
    model: str
    engine: str
    state: RuntimeState = RuntimeState.DISCONNECTED
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "model": self.model,
            "engine": self.engine,
            "state": self.state.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
        }


class SessionManager:
    def __init__(self, max_sessions: int = 8) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.RLock()
        self._max_sessions = max_sessions

    def create(self, model: str, engine: str) -> Session:
        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                raise ValueError(f"session limit of {self._max_sessions} reached")
            session = Session(id=f"sess_{uuid.uuid4().hex[:12]}", model=model, engine=engine)
            self._sessions[session.id] = session
            return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def list(self) -> list[Session]:
        with self._lock:
            return sorted(self._sessions.values(), key=lambda item: item.created_at)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def transition(self, session_id: str, target: RuntimeState, error: str | None = None) -> Session:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise KeyError(session_id)
            if target not in TRANSITIONS[session.state]:
                raise InvalidTransition(session.state, target)
            session.state = target
            session.updated_at = _now()
            session.error = error
            return session
