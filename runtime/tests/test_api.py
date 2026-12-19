"""End-to-end API tests against the fake engine."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Any

from fastapi.testclient import TestClient
import pytest

import jxcloud_runtime.server.app as app_module
from jxcloud_runtime.config import ConfigurationError, Settings
from jxcloud_runtime.model_store import DownloadError, DownloadResult, DownloadUnavailable
from jxcloud_runtime.server.app import create_app
from jxcloud_runtime.server.service import RuntimeService

from conftest import FakeEngine


def _load(client: TestClient, auth: dict[str, str], model: str = "fake-model") -> dict[str, Any]:
    response = client.post("/v1/sessions", json={"model": model}, headers=auth)
    assert response.status_code == 200, response.text
    return response.json()


def _parse_sse(text: str) -> list[Any]:
    events: list[Any] = []
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[len("data: ") :]
                events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_health_is_public(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_missing_and_invalid_keys_are_rejected(client: TestClient) -> None:
    missing = client.get("/v1/models")
    assert missing.status_code == 401
    assert missing.json()["error"]["type"] == "authentication_error"

    invalid = client.get("/v1/models", headers={"Authorization": "Bearer jx_wrong"})
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "invalid_api_key"


def test_chat_before_loading_a_model_is_503(client: TestClient, auth: dict[str, str]) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
        headers=auth,
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "runtime_not_ready"


def test_load_model_then_chat(client: TestClient, auth: dict[str, str], engine: FakeEngine) -> None:
    session = _load(client, auth)
    assert session["state"] == "READY"

    models = client.get("/v1/models", headers=auth).json()
    assert models["object"] == "list"
    assert [item["id"] for item in models["data"]] == ["fake-model"]

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
            ],
            "temperature": 0.2,
            "max_tokens": 16,
        },
        headers=auth,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello from fake"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
    assert engine.generated[0][0] == {"role": "system", "content": "be brief"}


def test_streaming_chat(
    client: TestClient, auth: dict[str, str], engine: FakeEngine
) -> None:
    _load(client, auth)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
        headers=auth,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    assert events[-1] == "[DONE]"
    chunks = [event for event in events[:-1] if isinstance(event, dict)]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    content = "".join(
        chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
    )
    assert content == "Hello from fake"
    final = chunks[-1]["choices"][0]
    assert final["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 3
    assert engine.generated


def test_usage_is_omitted_when_the_engine_does_not_report_it(
    settings: Settings, auth: dict[str, str]
) -> None:
    service = RuntimeService(engine=FakeEngine(report_usage=False))
    with TestClient(create_app(settings, service)) as client:
        _load(client, auth)
        body = client.post(
            "/v1/chat/completions",
            json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
            headers=auth,
        ).json()
    assert "usage" not in body


def test_embeddings_supported(client: TestClient, auth: dict[str, str]) -> None:
    _load(client, auth)
    response = client.post(
        "/v1/embeddings",
        json={"model": "fake-model", "input": ["ab", "abcd"]},
        headers=auth,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["embedding"] for item in body["data"]] == [[2.0, 0.5], [4.0, 0.5]]
    assert "usage" not in body


def test_embeddings_unsupported_is_an_accurate_400(
    settings: Settings, auth: dict[str, str]
) -> None:
    service = RuntimeService(engine=FakeEngine(embeddings=False))
    with TestClient(create_app(settings, service)) as client:
        _load(client, auth)
        response = client.post(
            "/v1/embeddings",
            json={"model": "fake-model", "input": "hello"},
            headers=auth,
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_feature"
    assert "embeddings" in response.json()["error"]["message"]


def test_validation_errors_use_the_openai_envelope(
    client: TestClient, auth: dict[str, str]
) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": []},
        headers=auth,
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "messages"


def test_unsupported_request_options_are_rejected(
    client: TestClient, auth: dict[str, str]
) -> None:
    _load(client, auth)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hi"}],
            "n": 2,
            "presence_penalty": 0.5,
        },
        headers=auth,
    )
    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "n > 1" in message
    assert "presence_penalty" in message


def test_metrics_are_measured_not_fabricated(
    client: TestClient, auth: dict[str, str]
) -> None:
    _load(client, auth)
    client.post(
        "/v1/chat/completions",
        json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
        headers=auth,
    )
    metrics = client.get("/v1/metrics", headers=auth).json()
    assert metrics["requests_total"] == 1
    assert metrics["requests_failed"] == 0
    assert metrics["usage_total"] == {"prompt_tokens": 4, "completion_tokens": 3}
    assert metrics["tokens_per_second"]["end_to_end_mean"] is not None
    # No TTFT was measured for a non-streaming request: report null, not zero.
    assert metrics["time_to_first_token_ms"]["mean"] is None
    assert metrics["engine"] == {"engine": "fake", "loaded": True}


def test_runtime_snapshot(client: TestClient, auth: dict[str, str]) -> None:
    _load(client, auth)
    runtime = client.get("/v1/runtime", headers=auth).json()
    assert runtime["state"] == "READY"
    assert runtime["engine"] == "fake"
    assert runtime["model"]["id"] == "fake-model"
    assert runtime["capabilities"]["streaming"] is True
    assert isinstance(runtime["hardware"], list)
    assert [provider["name"] for provider in runtime["providers"]] == ["local", "colab"]
    assert runtime["active_session"]["model"] == "fake-model"


def test_sessions_can_be_listed_and_deleted(client: TestClient, auth: dict[str, str]) -> None:
    session = _load(client, auth)
    listed = client.get("/v1/sessions", headers=auth).json()
    assert [item["id"] for item in listed["data"]] == [session["id"]]

    deleted = client.delete(f"/v1/sessions/{session['id']}", headers=auth)
    assert deleted.status_code == 200
    assert client.get("/v1/sessions", headers=auth).json()["data"] == []
    assert client.get("/v1/models", headers=auth).json()["data"] == []
    assert client.delete(f"/v1/sessions/{session['id']}", headers=auth).status_code == 404


def test_request_body_limit(api_key: str, auth: dict[str, str]) -> None:
    from jxcloud_runtime.auth import ApiKeySet, hash_api_key

    settings = Settings(
        api_keys=ApiKeySet([hash_api_key(api_key)]), max_request_bytes=64
    )
    with TestClient(create_app(settings, RuntimeService(engine=FakeEngine()))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "fake-model", "messages": [{"role": "user", "content": "x" * 200}]},
            headers=auth,
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


def test_generation_timeout(api_key: str, auth: dict[str, str]) -> None:
    from jxcloud_runtime.auth import ApiKeySet, hash_api_key

    class SlowEngine(FakeEngine):
        def generate(self, messages, params):  # type: ignore[no-untyped-def]
            time.sleep(0.2)
            return super().generate(messages, params)

    settings = Settings(
        api_keys=ApiKeySet([hash_api_key(api_key)]), request_timeout_seconds=0.01
    )
    service = RuntimeService(engine=SlowEngine())
    with TestClient(create_app(settings, service)) as client:
        _load(client, auth)
        response = client.post(
            "/v1/chat/completions",
            json={"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]},
            headers=auth,
        )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "timeout"


def test_unknown_route_has_the_error_envelope(client: TestClient) -> None:
    # Routing happens before router dependencies, so unknown paths are 404
    # even without a credential.
    for path in ("/does-not-exist", "/v1/does-not-exist"):
        response = client.get(path)
        assert response.status_code == 404
        assert response.json()["error"]["type"] == "not_found_error"


def test_unknown_engine_is_a_configuration_error(settings: Settings) -> None:
    configured = Settings(api_keys=settings.api_keys, engine="does-not-exist")
    with pytest.raises(ConfigurationError):
        create_app(configured)


def test_model_path_is_loaded_at_startup(
    auth: dict[str, str], settings: Settings
) -> None:
    configured = Settings(api_keys=settings.api_keys, model_path="models/local-checkpoint")
    service = RuntimeService(engine=FakeEngine())
    with TestClient(create_app(configured, service)) as client:
        response = client.get("/v1/models", headers=auth)
    assert response.status_code == 200
    assert response.json()["data"][0]["id"] == "models/local-checkpoint"


def test_model_download_requires_a_key(client: TestClient) -> None:
    response = client.post("/v1/models/download", json={"model": "org/name"})
    assert response.status_code == 401


def test_model_download_uses_the_configured_store(
    auth: dict[str, str],
    settings: Settings,
    service: RuntimeService,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured = replace(settings, model_dir=str(tmp_path))
    captured: dict[str, Any] = {}

    def fake_download(
        model: str, *, revision: str | None = None, cache_dir: str | None = None
    ) -> DownloadResult:
        captured.update(model=model, revision=revision, cache_dir=cache_dir)
        return DownloadResult(
            model=model,
            path=str(tmp_path / "snapshot"),
            size_bytes=42,
            revision=revision,
        )

    monkeypatch.setattr(app_module, "download_model", fake_download)

    with TestClient(create_app(configured, service)) as client:
        response = client.post(
            "/v1/models/download",
            json={"model": "org/name", "revision": "v1"},
            headers=auth,
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "model": "org/name",
        "path": str(tmp_path / "snapshot"),
        "size_bytes": 42,
        "revision": "v1",
        "local": False,
    }
    assert captured == {"model": "org/name", "revision": "v1", "cache_dir": str(tmp_path)}


def test_model_download_reports_download_failures(
    client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> DownloadResult:
        raise DownloadUnavailable("huggingface_hub is not installed")

    monkeypatch.setattr(app_module, "download_model", unavailable)
    response = client.post("/v1/models/download", json={"model": "org/name"}, headers=auth)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "download_unavailable"

    def broken(*args: Any, **kwargs: Any) -> DownloadResult:
        raise DownloadError("repository not found")

    monkeypatch.setattr(app_module, "download_model", broken)
    response = client.post("/v1/models/download", json={"model": "org/name"}, headers=auth)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "download_failed"


def test_model_download_validates_the_body(
    client: TestClient, auth: dict[str, str]
) -> None:
    response = client.post("/v1/models/download", json={"model": ""}, headers=auth)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"
