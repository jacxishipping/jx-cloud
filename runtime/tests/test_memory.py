"""Tests for the model memory estimator."""

from __future__ import annotations

import pytest

from jxcloud_runtime.memory import GIB, ModelSpec, estimate_memory, fits

SPEC = ModelSpec(
    name="test-7b",
    parameter_count=7_000_000_000,
    num_layers=32,
    num_kv_heads=8,
    head_dim=128,
    hidden_size=4096,
    max_context=8192,
)


def test_weights_follow_parameter_count_and_precision() -> None:
    fp16 = estimate_memory(SPEC, context_length=2048)
    int8 = estimate_memory(SPEC, context_length=2048, weight_bits=8)
    int4 = estimate_memory(SPEC, context_length=2048, weight_bits=4)

    assert fp16.weights_bytes == 7_000_000_000 * 2
    assert int8.weights_bytes == fp16.weights_bytes // 2
    assert int4.weights_bytes == fp16.weights_bytes // 4


def test_kv_cache_grows_with_context_and_batch() -> None:
    short = estimate_memory(SPEC, context_length=1024)
    long = estimate_memory(SPEC, context_length=4096)
    batched = estimate_memory(SPEC, context_length=1024, batch_size=2)

    assert long.kv_cache_bytes == short.kv_cache_bytes * 4
    assert batched.kv_cache_bytes == short.kv_cache_bytes * 2
    # Weights do not depend on context length.
    assert long.weights_bytes == short.weights_bytes


def test_total_is_weights_plus_terms_and_explained() -> None:
    estimate = estimate_memory(SPEC, context_length=2048)
    subtotal = estimate.weights_bytes + estimate.kv_cache_bytes + estimate.activation_bytes
    assert estimate.overhead_bytes == int(subtotal * 0.10)
    assert estimate.fragmentation_reserve_bytes == int(subtotal * 0.05)
    assert estimate.total_bytes == subtotal + estimate.overhead_bytes + estimate.fragmentation_reserve_bytes
    assert len(estimate.terms) == 5
    assert any("weights" in term for term in estimate.terms)
    assert estimate.to_dict()["total_gib"] == round(estimate.total_bytes / GIB, 3)


def test_context_beyond_model_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        estimate_memory(SPEC, context_length=SPEC.max_context + 1)
    with pytest.raises(ValueError, match="positive"):
        estimate_memory(SPEC, context_length=0)


def test_invalid_spec_is_rejected() -> None:
    with pytest.raises(ValueError, match="num_layers must be positive"):
        ModelSpec(
            name="bad",
            parameter_count=1,
            num_layers=0,
            num_kv_heads=1,
            head_dim=1,
            hidden_size=1,
            max_context=1,
        )


def test_fit_decision_uses_safety_margin() -> None:
    estimate = estimate_memory(SPEC, context_length=2048)
    exactly_enough = fits(estimate, estimate.total_bytes)
    barely_enough = fits(estimate, int(estimate.total_bytes / 0.9) + 1)
    too_small = fits(estimate, estimate.total_bytes // 2)

    assert not exactly_enough.fits  # 10% margin means exact size is not enough
    assert barely_enough.fits
    assert not too_small.fits
    assert "short" in too_small.reasons[0]


def test_fit_without_detected_memory_is_honest() -> None:
    estimate = estimate_memory(SPEC, context_length=2048)
    result = fits(estimate, 0)
    assert not result.fits
    assert result.reasons == ("no memory was detected on the target device",)
