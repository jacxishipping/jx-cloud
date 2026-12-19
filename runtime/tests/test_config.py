"""Tests for environment-based settings."""

from __future__ import annotations

import pytest

from jxcloud_runtime.auth import generate_api_key, hash_api_key
from jxcloud_runtime.config import ConfigurationError, Settings


def test_missing_credentials_refuse_to_start() -> None:
    with pytest.raises(ConfigurationError, match="no API credential"):
        Settings.from_env({})


def test_api_key_is_hashed_not_stored() -> None:
    key = generate_api_key()
    settings = Settings.from_env({"JXCLOUD_API_KEY": key})
    assert settings.api_keys.verify(key)
    assert not settings.api_keys.verify(key + "x")


def test_hash_list_and_unauthenticated_mode() -> None:
    key = generate_api_key()
    settings = Settings.from_env({"JXCLOUD_API_KEY_HASHES": f"{hash_api_key(key)},"})
    assert settings.api_keys.verify(key)

    anonymous = Settings.from_env({"JXCLOUD_ALLOW_UNAUTHENTICATED": "1"})
    assert anonymous.allow_unauthenticated
    assert not anonymous.api_keys


def test_other_values_are_parsed() -> None:
    settings = Settings.from_env(
        {
            "JXCLOUD_ALLOW_UNAUTHENTICATED": "1",
            "JXCLOUD_HOST": "0.0.0.0",
            "JXCLOUD_PORT": "9000",
            "JXCLOUD_ENGINE": "llama.cpp",
            "JXCLOUD_MODEL": "org/model",
            "JXCLOUD_CONTEXT_LENGTH": "4096",
            "JXCLOUD_REQUEST_TIMEOUT": "12.5",
            "JXCLOUD_MAX_REQUEST_BYTES": "1234",
        }
    )
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000
    assert settings.engine == "llama.cpp"
    assert settings.model == "org/model"
    assert settings.context_length == 4096
    assert settings.request_timeout_seconds == 12.5
    assert settings.max_request_bytes == 1234
