"""Credential handling for the gateway.

The gateway keeps only hashes of client keys and compares in constant time. It
never logs or echoes a presented key.
"""

from __future__ import annotations

import hashlib
import hmac


def hash_api_key(key: str) -> str:
    if not key:
        raise ValueError("API key must not be empty")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class ApiKeySet:
    def __init__(self, hashes: list[str]) -> None:
        self._hashes = tuple(item.strip() for item in hashes if item and item.strip())

    def __bool__(self) -> bool:
        return bool(self._hashes)

    def verify(self, key: str) -> bool:
        presented = hash_api_key(key) if key else ""
        matched = False
        for expected in self._hashes:
            matched |= hmac.compare_digest(presented, expected)
        return matched
