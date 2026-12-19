"""Hugging Face Transformers adapter.

Dependencies are imported lazily so the runtime can start on a machine where
torch is not installed and report the incompatibility honestly.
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

_INSTALL_HINT = "pip install torch transformers accelerate"


@register
class TransformersEngine(InferenceEngine):
    name = "transformers"
    capabilities = EngineCapabilities(
        streaming=True,
        embeddings=False,
        chat_template=True,
        quantization_methods=("8bit", "4bit"),
        requires_gpu=False,
        notes=("Broad model compatibility; slower than dedicated serving engines.",),
    )

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._info: LoadedModelInfo | None = None
        self._lock = threading.RLock()

    @classmethod
    def detect_compatibility(cls, hardware: HardwareProfile) -> Compatibility:
        reasons: list[str] = []
        try:
            import torch  # noqa: F401, PLC0415
        except ImportError:
            return Compatibility(False, ("torch is not installed",), _INSTALL_HINT)
        try:
            import transformers  # noqa: F401, PLC0415
        except ImportError:
            return Compatibility(False, ("transformers is not installed",), _INSTALL_HINT)
        if hardware.has_gpu:
            gpu = hardware.primary_gpu
            reasons.append(f"CUDA device visible: {gpu.name if gpu else 'unknown'}")
        else:
            reasons.append("no GPU detected: generation runs on CPU and will be slow")
        return Compatibility(True, tuple(reasons), None)

    def initialize(self, config: dict[str, Any]) -> None:
        try:
            import torch  # noqa: F401, PLC0415
            import transformers  # noqa: F401, PLC0415
        except ImportError as exc:
            raise EngineUnavailable(f"transformers engine unavailable: {exc}; {_INSTALL_HINT}") from exc
        self._device_map = config.get("device_map", "auto")

    def load_model(
        self,
        model_ref: str,
        *,
        revision: str | None = None,
        quantization: str | None = None,
        context_length: int | None = None,
    ) -> LoadedModelInfo:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        with self._lock:
            kwargs: dict[str, Any] = {"revision": revision, "trust_remote_code": False}
            tokenizer = AutoTokenizer.from_pretrained(model_ref, revision=revision, trust_remote_code=False)
            if quantization:
                if quantization not in self.capabilities.quantization_methods:
                    raise UnsupportedFeature(f"transformers engine does not support {quantization!r}")
                try:
                    from transformers import BitsAndBytesConfig  # noqa: PLC0415
                except ImportError as exc:  # pragma: no cover - depends on install
                    raise UnsupportedFeature("bitsandbytes quantization is unavailable") from exc
                if quantization == "4bit":
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
                    )
                else:
                    kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                kwargs["device_map"] = self._device_map
            elif torch.cuda.is_available():
                kwargs["torch_dtype"] = "auto"
                kwargs["device_map"] = self._device_map
            model = AutoModelForCausalLM.from_pretrained(model_ref, **kwargs)
            if not torch.cuda.is_available() and not quantization:
                model = model.to("cpu")
            model.eval()
            resolved_context = context_length or getattr(model.config, "max_position_embeddings", None)
            self._model = model
            self._tokenizer = tokenizer
            self._info = LoadedModelInfo(
                id=model_ref,
                engine=self.name,
                context_length=resolved_context,
                quantization=quantization,
                dtype=str(next(model.parameters()).dtype),
                parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                extra={"revision": revision or "main"},
            )
            return self._info

    def unload_model(self) -> None:
        import torch  # noqa: PLC0415

        with self._lock:
            self._model = None
            self._tokenizer = None
            self._info = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _require_loaded(self) -> tuple[Any, Any]:
        if self._model is None or self._tokenizer is None:
            raise EngineUnavailable("no model is loaded")
        return self._model, self._tokenizer

    def _prompt(self, messages: list[dict[str, str]]) -> str:
        _, tokenizer = self._require_loaded()
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        lines = [f"{message['role']}: {message['content']}" for message in messages]
        lines.append("assistant:")
        return "\n".join(lines)

    def _generation_kwargs(self, params: GenerationParams) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_new_tokens": params.max_tokens,
            "do_sample": params.temperature > 0,
            "temperature": max(params.temperature, 1e-5),
            "top_p": params.top_p,
            "pad_token_id": getattr(self._tokenizer, "pad_token_id", None) or getattr(
                self._tokenizer, "eos_token_id", None
            ),
        }
        if params.stop:
            kwargs["stop_strings"] = list(params.stop)
            kwargs["tokenizer"] = self._tokenizer
        return kwargs

    def generate(self, messages: list[dict[str, str]], params: GenerationParams) -> GenerationResult:
        import torch  # noqa: PLC0415

        with self._lock:
            model, tokenizer = self._require_loaded()
            inputs = tokenizer(self._prompt(messages), return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, **self._generation_kwargs(params))
            new_tokens = output[0][inputs["input_ids"].shape[1] :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            finish = "stop"
            for marker in params.stop:
                if marker in text:
                    text = text[: text.index(marker)]
                    break
            else:
                if len(new_tokens) >= params.max_tokens:
                    finish = "length"
            return GenerationResult(
                text=text,
                finish_reason=finish,
                prompt_tokens=int(inputs["input_ids"].shape[1]),
                completion_tokens=int(len(new_tokens)),
                usage_reported=True,
            )

    def stream_generate(
        self, messages: list[dict[str, str]], params: GenerationParams
    ) -> Iterator[GenerationChunk]:
        import torch  # noqa: PLC0415
        from transformers import TextIteratorStreamer  # noqa: PLC0415

        with self._lock:
            model, tokenizer = self._require_loaded()
            inputs = tokenizer(self._prompt(messages), return_tensors="pt").to(model.device)
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            generation_kwargs = {**inputs, **self._generation_kwargs(params), "streamer": streamer}
            errors: list[BaseException] = []

            def run() -> None:
                try:
                    with torch.inference_mode():
                        model.generate(**generation_kwargs)
                except BaseException as exc:  # surfaced after the stream ends
                    errors.append(exc)
                    streamer.end()

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            prompt_tokens = int(inputs["input_ids"].shape[1])
            emitted = ""
            for piece in streamer:
                emitted += piece
                stop_at = next((emitted.index(marker) for marker in params.stop if marker in emitted), None)
                if stop_at is not None:
                    yield GenerationChunk(delta=emitted[:stop_at])
                    yield GenerationChunk(
                        delta="",
                        finish_reason="stop",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(tokenizer.encode(emitted[:stop_at], add_special_tokens=False)),
                    )
                    return
                yield GenerationChunk(delta=piece)
            thread.join(timeout=5)
            if errors:
                raise errors[0]
            completion = len(tokenizer.encode(emitted, add_special_tokens=False))
            yield GenerationChunk(
                delta="",
                finish_reason="length" if completion >= params.max_tokens else "stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion,
            )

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
                    "vram_peak_bytes": torch.cuda.max_memory_allocated(0),
                }
            )
        else:
            metrics["device"] = "cpu"
        return metrics

    def shutdown(self) -> None:
        self.unload_model()
