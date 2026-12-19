"""vLLM adapter.

The in-process ``LLM`` API does not stream; for streaming, serve vLLM's own
OpenAI-compatible server and route through the gateway. The adapter reports
that limitation instead of imitating a stream.
"""

from __future__ import annotations

import gc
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
    UnsupportedFeature,
)
from . import register

_INSTALL_HINT = "pip install vllm"


@register
class VLLMEngine(InferenceEngine):
    name = "vllm"
    capabilities = EngineCapabilities(
        streaming=False,
        embeddings=False,
        chat_template=True,
        quantization_methods=("awq", "gptq", "fp8", "bnb"),
        requires_gpu=True,
        notes=("In-process generation only. Use the vLLM OpenAI server for streaming.",),
    )

    def __init__(self) -> None:
        self._llm: Any = None
        self._tokenizer: Any = None
        self._info: LoadedModelInfo | None = None
        self._lock = threading.RLock()

    @classmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        try:
            import vllm  # noqa: F401, PLC0415
        except ImportError:
            return Compatibility(False, ("vllm is not installed",), _INSTALL_HINT)
        if not hardware.has_gpu:
            return Compatibility(
                False,
                ("vLLM requires a GPU; none was detected",),
                None,
            )
        return Compatibility(True, ("vLLM importable and a GPU is visible",), None)

    def initialize(self, config: dict[str, Any]) -> None:
        try:
            import vllm  # noqa: F401, PLC0415
        except ImportError as exc:
            raise EngineUnavailable(f"vLLM engine unavailable: {exc}; {_INSTALL_HINT}") from exc
        self._gpu_memory_utilization = float(config.get("gpu_memory_utilization", 0.90))

    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo:
        from vllm import LLM  # noqa: PLC0415

        with self._lock:
            self._llm = LLM(
                model=model_ref,
                revision=revision,
                quantization=quantization,
                max_model_len=context_length,
                gpu_memory_utilization=getattr(self, "_gpu_memory_utilization", 0.90),
                trust_remote_code=False,
            )
            self._tokenizer = self._llm.get_tokenizer()
            self._info = LoadedModelInfo(
                id=model_ref,
                engine=self.name,
                context_length=context_length
                or getattr(self._llm.llm_engine.model_config, "max_model_len", None),
                quantization=quantization,
                dtype=str(getattr(self._llm.llm_engine.model_config, "dtype", "")),
                parameter_count=None,
                extra={"revision": revision or "main"},
            )
            return self._info

    def unload_model(self) -> None:
        import torch  # noqa: PLC0415

        with self._lock:
            self._llm = None
            self._tokenizer = None
            self._info = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _require_loaded(self) -> tuple[Any, Any]:
        if self._llm is None or self._tokenizer is None:
            raise EngineUnavailable("no model is loaded")
        return self._llm, self._tokenizer

    def generate(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult:
        from vllm import SamplingParams  # noqa: PLC0415

        with self._lock:
            llm, tokenizer = self._require_loaded()
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            sampling = SamplingParams(
                temperature=params.temperature,
                top_p=params.top_p,
                max_tokens=params.max_tokens,
                stop=list(params.stop) or None,
            )
            outputs = llm.generate([prompt], sampling)
            output = outputs[0]
            completion = output.outputs[0]
            return GenerationResult(
                text=completion.text,
                finish_reason=completion.finish_reason or "stop",
                prompt_tokens=len(output.prompt_token_ids),
                completion_tokens=len(completion.token_ids),
                usage_reported=True,
            )

    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        raise UnsupportedFeature(
            "the in-process vLLM engine does not stream; serve vLLM's OpenAI endpoint instead"
        )
        yield  # pragma: no cover - keeps this a generator for typing

    def get_model_info(self) -> LoadedModelInfo | None:
        return self._info

    def get_runtime_metrics(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {"engine": self.name}
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            return metrics
        if torch.cuda.is_available():
            metrics.update(
                {
                    "device": torch.cuda.get_device_name(0),
                    "vram_allocated_bytes": torch.cuda.memory_allocated(0),
                    "vram_reserved_bytes": torch.cuda.memory_reserved(0),
                }
            )
        return metrics

    def shutdown(self) -> None:
        self.unload_model()
