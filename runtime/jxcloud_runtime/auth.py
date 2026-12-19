"""API credential handling.

Keys are generated with the standard library's CSPRNG and stored only as
SHA-256 hashes. Comparison is constant time and keys are never logged.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

API_KEY_PREFIX = "jx_"
_MIN_KEY_BYTES = 32


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(_MIN_KEY_BYTES)


def hash_api_key(key: str) -> str:
    if not key:
        raise ValueError("API key must not be empty")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def verify_api_key(key: str, expected_hash: str) -> bool:
    if not key or not expected_hash:
        return False
    return hmac.compare_digest(hash_api_key(key), expected_hash)


def mask_api_key(key: str) -> str:
    """Show enough to identify a key without revealing it."""
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:5]}...{key[-4:]}"


class ApiKeySet:
    """One or more accepted key hashes."""

    def __init__(self, hashes: list[str]) -> None:
        self._hashes = tuple(item.strip() for item in hashes if item and item.strip())

    @classmethod
    def from_csv(cls, raw: str) -> "ApiKeySet":
        return cls(raw.split(",") if raw else [])

    def __bool__(self) -> bool:
        return bool(self._hashes)

    def verify(self, key: str) -> bool:
        # Check every hash so timing does not depend on which key matched.
        matched = False
        for expected in self._hashes:
            matched |= verify_api_key(key, expected)
        return matched
