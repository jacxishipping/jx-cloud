"""Tests for API key handling."""

from __future__ import annotations

import pytest

from jxcloud_runtime.auth import (
    ApiKeySet,
    generate_api_key,
    hash_api_key,
    mask_api_key,
    verify_api_key,
)


def test_generated_keys_are_unique_and_prefixed() -> None:
    keys = {generate_api_key() for _ in range(20)}
    assert len(keys) == 20
    assert all(key.startswith("jx_") for key in keys)


def test_hashing_is_deterministic_and_verifiable() -> None:
    key = generate_api_key()
    digest = hash_api_key(key)
    assert digest == hash_api_key(key)
    assert digest != key
    assert verify_api_key(key, digest)
    assert not verify_api_key(key + "x", digest)
    assert not verify_api_key("", digest)


def test_empty_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        hash_api_key("")


def test_key_set_accepts_any_configured_hash() -> None:
    first, second = generate_api_key(), generate_api_key()
    keys = ApiKeySet([hash_api_key(first), hash_api_key(second)])
    assert keys.verify(first)
    assert keys.verify(second)
    assert not keys.verify(generate_api_key())
    assert bool(keys)


def test_key_set_from_csv_ignores_blanks() -> None:
    key = generate_api_key()
    keys = ApiKeySet.from_csv(f" , {hash_api_key(key)} ,")
    assert keys.verify(key)
    assert not ApiKeySet.from_csv("")


def test_masked_key_does_not_reveal_the_secret() -> None:
    key = generate_api_key()
    masked = mask_api_key(key)
    assert masked.startswith("jx_")
    assert key not in masked
    assert masked.endswith(key[-4:])
    assert mask_api_key("") == ""
    assert mask_api_key("short") == "*****"
