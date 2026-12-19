"""Model memory estimation.

Parameter count alone never determines VRAM requirements, so the estimate is
broken into weights, KV cache, activations, runtime overhead and a
fragmentation reserve. Each term is returned with an explanation.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameter_count: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    max_context: int
    default_weight_bits: int = 16

    def __post_init__(self) -> None:
        for field_name in ("parameter_count", "num_layers", "num_kv_heads", "head_dim", "max_context"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")


@dataclass(frozen=True)
class MemoryEstimate:
    weights_bytes: int
    kv_cache_bytes: int
    activation_bytes: int
    overhead_bytes: int
    fragmentation_reserve_bytes: int
    total_bytes: int
    terms: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "weights_bytes": self.weights_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "activation_bytes": self.activation_bytes,
            "overhead_bytes": self.overhead_bytes,
            "fragmentation_reserve_bytes": self.fragmentation_reserve_bytes,
            "total_bytes": self.total_bytes,
            "total_gib": round(self.total_bytes / GIB, 3),
            "terms": list(self.terms),
        }


@dataclass(frozen=True)
class FitResult:
    fits: bool
    available_bytes: int
    required_bytes: int
    headroom_bytes: int
    reasons: tuple[str, ...]


def estimate_memory(
    spec: ModelSpec,
    *,
    context_length: int,
    batch_size: int = 1,
    weight_bits: int | None = None,
    kv_dtype_bytes: int = 2,
    overhead_ratio: float = 0.10,
    fragmentation_ratio: float = 0.05,
) -> MemoryEstimate:
    """Estimate memory for a model configuration.

    weights = parameter_count * bits_per_weight / 8
    kv      = 2 (K and V) * layers * kv_heads * head_dim * tokens * batch * dtype
    activations are approximated from hidden size and batch, since exact
    values depend on the engine's kernels.
    """
    if context_length <= 0:
        raise ValueError("context_length must be positive")
    if context_length > spec.max_context:
        raise ValueError(
            f"context_length {context_length} exceeds the model's {spec.max_context}"
        )
    bits = weight_bits if weight_bits is not None else spec.default_weight_bits
    if bits <= 0:
        raise ValueError("weight_bits must be positive")

    weights = spec.parameter_count * bits // 8
    kv_cache = (
        2
        * spec.num_layers
        * spec.num_kv_heads
        * spec.head_dim
        * context_length
        * batch_size
        * kv_dtype_bytes
    )
    activation = spec.hidden_size * context_length * batch_size * kv_dtype_bytes
    subtotal = weights + kv_cache + activation
    overhead = int(subtotal * overhead_ratio)
    fragmentation = int(subtotal * fragmentation_ratio)
    total = subtotal + overhead + fragmentation

    terms = (
        f"weights: {weights / GIB:.2f} GiB = {spec.parameter_count:,} params x {bits} bits",
        (
            f"kv cache: {kv_cache / GIB:.2f} GiB = 2 x {spec.num_layers} layers x "
            f"{spec.num_kv_heads} kv heads x {spec.head_dim} head dim x "
            f"{context_length} tokens x batch {batch_size} x {kv_dtype_bytes} bytes"
        ),
        (
            f"activations: {activation / GIB:.2f} GiB = hidden {spec.hidden_size} x "
            f"{context_length} tokens x batch {batch_size} x {kv_dtype_bytes} bytes"
        ),
        f"runtime overhead: {overhead / GIB:.2f} GiB ({overhead_ratio:.0%} of subtotal)",
        (
            f"fragmentation reserve: {fragmentation / GIB:.2f} GiB "
            f"({fragmentation_ratio:.0%} of subtotal)"
        ),
    )
    return MemoryEstimate(
        weights_bytes=weights,
        kv_cache_bytes=kv_cache,
        activation_bytes=activation,
        overhead_bytes=overhead,
        fragmentation_reserve_bytes=fragmentation,
        total_bytes=total,
        terms=terms,
    )


def fits(
    estimate: MemoryEstimate,
    available_bytes: int,
    *,
    safety_margin: float = 0.10,
) -> FitResult:
    """Decide whether an estimate fits, keeping a safety margin."""
    if available_bytes <= 0:
        return FitResult(
            fits=False,
            available_bytes=available_bytes,
            required_bytes=estimate.total_bytes,
            headroom_bytes=0,
            reasons=("no memory was detected on the target device",),
        )
    usable = int(available_bytes * (1 - safety_margin))
    headroom = usable - estimate.total_bytes
    reasons: list[str] = []
    if headroom >= 0:
        reasons.append(
            f"estimate needs {estimate.total_bytes / GIB:.2f} GiB; "
            f"{usable / GIB:.2f} GiB usable after a {safety_margin:.0%} safety margin"
        )
    else:
        reasons.append(
            f"estimate needs {estimate.total_bytes / GIB:.2f} GiB but only "
            f"{usable / GIB:.2f} GiB is usable after a {safety_margin:.0%} safety margin "
            f"({-headroom / GIB:.2f} GiB short)"
        )
    if estimate.kv_cache_bytes > estimate.weights_bytes:
        reasons.append("KV cache dominates: reduce context length or batch size")
    return FitResult(
        fits=headroom >= 0,
        available_bytes=available_bytes,
        required_bytes=estimate.total_bytes,
        headroom_bytes=headroom,
        reasons=tuple(reasons),
    )
