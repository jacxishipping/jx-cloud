import json

import httpx
import pytest

from jxcloud_sdk import JXCloud, JXCloudConnectionError, JXCloudError


def sse(*chunks: dict | str) -> bytes:
    lines = []
    for chunk in chunks:
        payload = chunk if isinstance(chunk, str) else json.dumps(chunk)
        lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode()


def make_client(handler) -> JXCloud:
    return JXCloud("http://runtime.test/", api_key="jx_test", transport=httpx.MockTransport(handler))


def test_health_and_base_url_normalization():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        assert request.headers["authorization"] == "Bearer jx_test"
        return httpx.Response(200, json={"status": "ok"})

    client = make_client(handler)
    assert client.health() == {"status": "ok"}
    assert client.base_url == "http://runtime.test"


def test_models_returns_data_list():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"object": "list", "data": [{"id": "m", "owned_by": "jx"}]})

    assert make_client(handler).models() == [{"id": "m", "owned_by": "jx"}]


def test_models_empty_runtime():
    handler = lambda request: httpx.Response(200, json={"object": "list", "data": []})
    assert make_client(handler).models() == []


def test_download_model_posts_to_the_model_store():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models/download"
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"model": "org/name", "path": "/models/name", "size_bytes": 10, "local": False},
        )

    result = make_client(handler).download_model("org/name", revision="v1")
    assert seen == {"model": "org/name", "revision": "v1"}
    assert result["path"] == "/models/name"


def test_chat_posts_messages_and_options():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]},
        )

    result = make_client(handler).chat(
        "m", [{"role": "user", "content": "hello"}], max_tokens=8
    )
    assert seen == {"model": "m", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8}
    assert result["choices"][0]["message"]["content"] == "hi"


def test_stream_chat_yields_text_deltas():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse(
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                "[DONE]",
            ),
        )

    assert "".join(make_client(handler).stream_chat("m", [{"role": "user", "content": "hi"}])) == "Hello"


def test_stream_chat_raises_on_error_chunk():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse({"error": {"message": "engine failed", "code": "engine_error"}}),
        )

    with pytest.raises(JXCloudError) as caught:
        list(make_client(handler).stream_chat("m", [{"role": "user", "content": "hi"}]))
    assert caught.value.message == "engine failed"
    assert caught.value.code == "engine_error"


def test_api_error_uses_openai_message():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "invalid API key", "type": "authentication_error", "code": "unauthorized"}},
        )

    with pytest.raises(JXCloudError) as caught:
        make_client(handler).models()
    assert caught.value.status_code == 401
    assert caught.value.message == "invalid API key"
    assert caught.value.error_type == "authentication_error"


def test_api_error_without_json_falls_back_to_body():
    handler = lambda request: httpx.Response(502, text="upstream exploded")
    with pytest.raises(JXCloudError) as caught:
        make_client(handler).health()
    assert caught.value.status_code == 502
    assert caught.value.message == "upstream exploded"


def test_connection_errors_are_wrapped():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(JXCloudConnectionError):
        make_client(handler).health()


def test_sessions_create_and_delete():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert json.loads(request.content) == {"model": "m", "engine": "transformers"}
            return httpx.Response(200, json={"id": "s1", "model": "m", "state": "ready"})
        if request.method == "DELETE":
            assert request.url.path == "/v1/sessions/s1"
            return httpx.Response(200, json={"deleted": "s1"})
        return httpx.Response(200, json={"object": "list", "data": [{"id": "s1"}]})

    client = make_client(handler)
    assert client.create_session("m", engine="transformers")["id"] == "s1"
    assert client.sessions() == [{"id": "s1"}]
    assert client.delete_session("s1") == {"deleted": "s1"}


def test_embeddings_posts_input():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"model": "e", "input": ["a", "b"]}
        return httpx.Response(200, json={"data": [{"embedding": [0.1]}]})

    assert make_client(handler).embeddings("e", ["a", "b"])["data"][0]["embedding"] == [0.1]
