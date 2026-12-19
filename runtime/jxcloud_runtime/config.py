"""Runtime settings loaded from the environment.

Secure by default: the server refuses to start without a credential unless
unauthenticated access is explicitly allowed for local development.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .auth import ApiKeySet, generate_api_key, hash_api_key


class ConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    api_keys: ApiKeySet
    allow_unauthenticated: bool = False
    host: str = "127.0.0.1"
    port: int = 8310
    request_timeout_seconds: float = 300.0
    max_request_bytes: int = 2_000_000
    engine: str = "transformers"
    model: str | None = None
    model_path: str | None = None
    model_dir: str | None = None
    context_length: int | None = None
    engine_config: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        hashes: list[str] = []
        if values.get("JXCLOUD_API_KEY_HASHES"):
            hashes.extend(values["JXCLOUD_API_KEY_HASHES"].split(","))
        if values.get("JXCLOUD_API_KEY"):
            hashes.append(hash_api_key(values["JXCLOUD_API_KEY"]))
        allow_anonymous = values.get("JXCLOUD_ALLOW_UNAUTHENTICATED") == "1"
        keys = ApiKeySet(hashes)
        if not keys and not allow_anonymous:
            raise ConfigurationError(
                "no API credential configured. Set JXCLOUD_API_KEY (or "
                "JXCLOUD_API_KEY_HASHES). To run without auth on localhost set "
                "JXCLOUD_ALLOW_UNAUTHENTICATED=1."
            )
        return cls(
            api_keys=keys,
            allow_unauthenticated=allow_anonymous,
            host=values.get("JXCLOUD_HOST", "127.0.0.1"),
            port=int(values.get("JXCLOUD_PORT", "8310")),
            request_timeout_seconds=float(values.get("JXCLOUD_REQUEST_TIMEOUT", "300")),
            max_request_bytes=int(values.get("JXCLOUD_MAX_REQUEST_BYTES", "2000000")),
            engine=values.get("JXCLOUD_ENGINE", "transformers"),
            model=values.get("JXCLOUD_MODEL"),
            model_path=values.get("JXCLOUD_MODEL_PATH"),
            model_dir=values.get("JXCLOUD_MODEL_DIR"),
            context_length=int(values["JXCLOUD_CONTEXT_LENGTH"])
            if values.get("JXCLOUD_CONTEXT_LENGTH")
            else None,
        )


def generate_development_key() -> tuple[str, str]:
    """Return (plain key, hash). The plain key is shown once to the operator."""
    key = generate_api_key()
    return key, hash_api_key(key)
