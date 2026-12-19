"""Tests for the runtime state machine and session registry."""

from __future__ import annotations

import pytest

from jxcloud_runtime.session import (
    InvalidTransition,
    RuntimeState,
    SessionManager,
    TRANSITIONS,
)


def test_valid_transition_is_recorded() -> None:
    sessions = SessionManager()
    session = sessions.create("model-a", "fake")
    updated = sessions.transition(session.id, RuntimeState.CONNECTING)
    assert updated.state is RuntimeState.CONNECTING
    assert updated.updated_at >= updated.created_at


def test_invalid_transition_is_rejected() -> None:
    sessions = SessionManager()
    session = sessions.create("model-a", "fake")
    with pytest.raises(InvalidTransition):
        sessions.transition(session.id, RuntimeState.READY)
    assert sessions.get(session.id).state is RuntimeState.DISCONNECTED


def test_missing_session_transition_raises_key_error() -> None:
    with pytest.raises(KeyError):
        SessionManager().transition("nope", RuntimeState.CONNECTING)


def test_session_limit_is_enforced() -> None:
    sessions = SessionManager(max_sessions=2)
    sessions.create("a", "fake")
    sessions.create("b", "fake")
    with pytest.raises(ValueError, match="limit"):
        sessions.create("c", "fake")


def test_list_and_delete() -> None:
    sessions = SessionManager()
    first = sessions.create("a", "fake")
    second = sessions.create("b", "fake")
    assert {item.id for item in sessions.list()} == {first.id, second.id}
    assert sessions.delete(first.id)
    assert not sessions.delete(first.id)
    assert [item.id for item in sessions.list()] == [second.id]


def test_every_state_is_reachable_from_disconnected() -> None:
    reached = {RuntimeState.DISCONNECTED}
    frontier = [RuntimeState.DISCONNECTED]
    while frontier:
        current = frontier.pop()
        for target in TRANSITIONS[current]:
            if target not in reached:
                reached.add(target)
                frontier.append(target)
    assert reached == set(RuntimeState)
