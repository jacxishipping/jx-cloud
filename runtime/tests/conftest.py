"""Shared fixtures. The fake engine exists only in tests."""

from __future__ import annotations

from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from jxcloud_runtime.auth import ApiKeySet, hash_api_key
from jxcloud_runtime.config import Settings
from jxcloud_runtime.engines.base import (
    Compatibility,
    EngineCapabilities,
    GenerationChunk,
    GenerationParams,
    GenerationResult,
    InferenceEngine,
    LoadedModelInfo,
    UnsupportedFeature,
)
from jxcloud_runtime.hardware import HardwareProfile
from jxcloud_runtime.server.app import create_app
from jxcloud_runtime.server.service import RuntimeService

TEST_KEY = "jx_" + "test-key-" * 5


class FakeEngine(InferenceEngine):
    name = "fake"
    capabilities = EngineCapabilities(streaming=True, embeddings=True, chat_template=True)

    def __init__(self, *, report_usage: bool = True, embeddings: bool = True) -> None:
        self.report_usage = report_usage
        self.embeddings = embeddings
        self._info: LoadedModelInfo | None = None
        self.initialized = False
        self.generated: list[list[dict[str, str]]] = []

    @classmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        return Compatibility(True, ("test engine",), None)

    def initialize(self, config: dict[str, Any]) -> None:
        self.initialized = True

    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo:
        self._info = LoadedModelInfo(
            id=model_ref, engine=self.name, context_length=context_length or 2048
        )
        return self._info

    def unload_model(self) -> None:
        self._info = None

    def generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> GenerationResult:
        self.generated.append(messages)
        return GenerationResult(
            text="Hello from fake",
            finish_reason="stop",
            prompt_tokens=4 if self.report_usage else None,
            completion_tokens=3 if self.report_usage else None,
            usage_reported=self.report_usage,
        )

    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        self.generated.append(messages)
        yield GenerationChunk(delta="Hello")
        yield GenerationChunk(delta=" from")
        yield GenerationChunk(delta=" fake")
        yield GenerationChunk(
            delta="",
            finish_reason="stop",
            prompt_tokens=4 if self.report_usage else None,
            completion_tokens=3 if self.report_usage else None,
        )

    def embed(self, inputs: list[str]) -> list[list[float]]:
        if not self.embeddings:
            raise UnsupportedFeature("fake engine was configured without embeddings")
        return [[float(len(item)), 0.5] for item in inputs]

    def get_model_info(self) -> LoadedModelInfo | None:
        return self._info

    def get_runtime_metrics(self) -> dict[str, Any]:
        return {"engine": self.name, "loaded": self._info is not None}

    def shutdown(self) -> None:
        self._info = None


@pytest.fixture
def api_key() -> str:
    return TEST_KEY


@pytest.fixture
def settings(api_key: str) -> Settings:
    return Settings(api_keys=ApiKeySet([hash_api_key(api_key)]))


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def service(engine: FakeEngine) -> RuntimeService:
    return RuntimeService(engine=engine)


@pytest.fixture
def client(settings: Settings, service: RuntimeService) -> Iterator[TestClient]:
    with TestClient(create_app(settings, service)) as test_client:
        yield test_client


@pytest.fixture
def auth(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}
