"""Common inference engine contract.

Adapters live in sibling modules and are registered in ``ENGINES``. The rest
of the runtime depends only on this interface, never on a specific engine.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..hardware import HardwareProfile


class EngineUnavailable(RuntimeError):
    """The engine's dependencies are not installed or cannot run here."""


class UnsupportedFeature(RuntimeError):
    """The engine does not support the requested operation."""


@dataclass(frozen=True)
class EngineCapabilities:
    streaming: bool
    embeddings: bool
    chat_template: bool
    quantization_methods: tuple[str, ...] = ()
    requires_gpu: bool = False
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Compatibility:
    available: bool
    reasons: tuple[str, ...]
    install_hint: str | None = None


@dataclass(frozen=True)
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 256
    stop: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationChunk:
    delta: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    usage_reported: bool


@dataclass(frozen=True)
class LoadedModelInfo:
    id: str
    engine: str
    context_length: int | None = None
    quantization: str | None = None
    dtype: str | None = None
    parameter_count: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class InferenceEngine(abc.ABC):
    name: str
    capabilities: EngineCapabilities

    @classmethod
    @abc.abstractmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        """Report whether this engine can run on the given hardware."""

    @abc.abstractmethod
    def initialize(self, config: dict[str, Any]) -> None:
        """Validate dependencies without loading weights."""

    @abc.abstractmethod
    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo: ...

    @abc.abstractmethod
    def unload_model(self) -> None: ...

    @abc.abstractmethod
    def generate(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult: ...

    @abc.abstractmethod
    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]: ...

    @abc.abstractmethod
    def get_model_info(self) -> LoadedModelInfo | None: ...

    @abc.abstractmethod
    def get_runtime_metrics(self) -> dict[str, Any]: ...

    @abc.abstractmethod
    def shutdown(self) -> None: ...

    def embed(self, inputs: list[str]) -> list[list[float]]:
        raise UnsupportedFeature(f"{self.name} does not support embeddings")

    def install(self) -> None:
        """Install dependencies for this engine.

        Adapters override this with the exact command for their environment;
        the base implementation refuses rather than pretending to install.
        """
        raise EngineUnavailable(f"{self.name} has no automated installer")

    @property
    def is_loaded(self) -> bool:
        return self.get_model_info() is not None
