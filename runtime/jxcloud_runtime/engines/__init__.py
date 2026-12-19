"""Engine registry. Importing this module does not import heavy dependencies."""

from __future__ import annotations

from .base import (
    Compatibility,
    EngineCapabilities,
    EngineUnavailable,
    GenerationChunk,
    GenerationParams,
    GenerationResult,
    InferenceEngine,
    LoadedModelInfo,
    UnsupportedFeature,
)

ENGINES: dict[str, type[InferenceEngine]] = {}


def register(engine: type[InferenceEngine]) -> type[InferenceEngine]:
    ENGINES[engine.name] = engine
    return engine


def get_engine_class(name: str) -> type[InferenceEngine]:
    if name not in ENGINES:
        raise KeyError(f"unknown engine {name!r}; known: {', '.join(sorted(ENGINES))}")
    return ENGINES[name]


def engine_names() -> list[str]:
    return sorted(ENGINES)


def _load_adapters() -> None:
    from . import llama_cpp_engine, sglang_engine, transformers_engine, vllm_engine  # noqa: F401, PLC0415

    _ = (llama_cpp_engine, sglang_engine, transformers_engine, vllm_engine)


_load_adapters()

__all__ = [
    "ENGINES",
    "Compatibility",
    "EngineCapabilities",
    "EngineUnavailable",
    "GenerationChunk",
    "GenerationParams",
    "GenerationResult",
    "InferenceEngine",
    "LoadedModelInfo",
    "UnsupportedFeature",
    "engine_names",
    "get_engine_class",
    "register",
]
