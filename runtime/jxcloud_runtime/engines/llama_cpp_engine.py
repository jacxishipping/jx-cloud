"""llama.cpp adapter for GGUF models with optional GPU offload."""

from __future__ import annotations

import os
import threading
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

_INSTALL_HINT = "pip install llama-cpp-python"


@register
class LlamaCppEngine(InferenceEngine):
    name = "llama.cpp"
    capabilities = EngineCapabilities(
        streaming=True,
        embeddings=True,
        chat_template=True,
        quantization_methods=("gguf", "q4_k_m", "q5_k_m", "q8_0"),
        requires_gpu=False,
        notes=("GGUF models; GPU offload depends on the llama.cpp build.",),
    )

    def __init__(self) -> None:
        self._llm: Any = None
        self._info: LoadedModelInfo | None = None
        self._lock = threading.RLock()

    @classmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        try:
            import llama_cpp  # noqa: F401, PLC0415
        except ImportError:
            return Compatibility(False, ("llama-cpp-python is not installed",), _INSTALL_HINT)
        reasons = ["llama.cpp runtime importable"]
        gpu_offload = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        if callable(gpu_offload):
            supported = bool(gpu_offload())
            reasons.append(f"GPU offload {'supported' if supported else 'unsupported'} by this build")
            if supported and not hardware.has_gpu:
                reasons.append("no GPU detected: offload will fall back to CPU")
        return Compatibility(True, tuple(reasons), None)

    def initialize(self, config: dict[str, Any]) -> None:
        try:
            import llama_cpp  # noqa: F401, PLC0415
        except ImportError as exc:
            raise EngineUnavailable(f"llama.cpp engine unavailable: {exc}; {_INSTALL_HINT}") from exc
        self._n_gpu_layers = int(config.get("n_gpu_layers", 0))
        self._threads = config.get("n_threads")

    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo:
        from llama_cpp import Llama  # noqa: PLC0415

        if revision:
            raise EngineUnavailable("llama.cpp loads local GGUF files; revisions apply to repository downloads")
        if not os.path.exists(model_ref):
            raise EngineUnavailable(
                f"GGUF file not found at {model_ref!r}; download it with the model manager first"
            )
        with self._lock:
            self._llm = Llama(
                model_path=model_ref,
                n_ctx=context_length or 4096,
                n_gpu_layers=getattr(self, "_n_gpu_layers", 0),
                n_threads=getattr(self, "_threads", None),
                verbose=False,
            )
            self._info = LoadedModelInfo(
                id=model_ref,
                engine=self.name,
                context_length=context_length or 4096,
                quantization=quantization,
                dtype=None,
                parameter_count=self._llm.metadata.get("general.parameter_count")
                if getattr(self._llm, "metadata", None)
                else None,
                extra={"n_gpu_layers": getattr(self, "_n_gpu_layers", 0)},
            )
            return self._info

    def unload_model(self) -> None:
        with self._lock:
            self._llm = None
            self._info = None

    def _require_loaded(self) -> Any:
        if self._llm is None:
            raise EngineUnavailable("no model is loaded")
        return self._llm

    def _kwargs(self, params: GenerationParams) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        if params.stop:
            kwargs["stop"] = list(params.stop)
        return kwargs

    def generate(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult:
        with self._lock:
            llm = self._require_loaded()
            response = llm.create_chat_completion(
                messages=messages, stream=False, **self._kwargs(params)
            )
            choice = response["choices"][0]
            usage = response.get("usage") or {}
            return GenerationResult(
                text=choice["message"]["content"] or "",
                finish_reason=choice.get("finish_reason") or "stop",
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                usage_reported=bool(usage),
            )

    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        with self._lock:
            llm = self._require_loaded()
            stream = llm.create_chat_completion(messages=messages, stream=True, **self._kwargs(params))
            for event in stream:
                choice = event["choices"][0]
                delta = choice.get("delta") or {}
                usage = event.get("usage") or {}
                if delta.get("content"):
                    yield GenerationChunk(delta=delta["content"])
                if choice.get("finish_reason"):
                    yield GenerationChunk(
                        delta="",
                        finish_reason=choice["finish_reason"],
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                    )
                    return
            yield GenerationChunk(delta="", finish_reason="stop")

    def embed(self, inputs: list[str]) -> list[list[float]]:
        with self._lock:
            llm = self._require_loaded()
            return [llm.create_embedding(text)["data"][0]["embedding"] for text in inputs]

    def get_model_info(self) -> LoadedModelInfo | None:
        return self._info

    def get_runtime_metrics(self) -> dict[str, Any]:
        return {"engine": self.name, "loaded": self._llm is not None}

    def shutdown(self) -> None:
        self.unload_model()
