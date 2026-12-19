"""SGLang adapter placeholder.

The engine is intentionally not implemented in this release. It registers so
``jxcloud engines list`` can show the gap, and every operation fails with an
explicit message rather than pretending to work.
"""

from __future__ import annotations

from typing import Any, Iterator

from ..hardware import HardwareProfile
from .base import (
    Compatibility,
    EngineCapabilities,
    EngineUnavailable,
    GenerationChunk,
    GenerationParams,
    GenerationResult,
    InferenceEngine,
    LoadedModelInfo,
)
from . import register

_MESSAGE = "SGLang support is planned but not implemented in this release"


@register
class SGLangEngine(InferenceEngine):
    name = "sglang"
    capabilities = EngineCapabilities(
        streaming=False,
        embeddings=False,
        chat_template=True,
        notes=(_MESSAGE,),
    )

    @classmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        return Compatibility(False, (_MESSAGE,), None)

    def initialize(self, config: dict[str, Any]) -> None:
        raise EngineUnavailable(_MESSAGE)

    def load_model(self, model_ref: str, **kwargs: Any) -> LoadedModelInfo:
        raise EngineUnavailable(_MESSAGE)

    def unload_model(self) -> None:
        return None

    def generate(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult:
        raise EngineUnavailable(_MESSAGE)

    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        raise EngineUnavailable(_MESSAGE)
        yield  # pragma: no cover

    def get_model_info(self) -> LoadedModelInfo | None:
        return None

    def get_runtime_metrics(self) -> dict[str, Any]:
        return {"engine": self.name, "implemented": False}

    def shutdown(self) -> None:
        return None
