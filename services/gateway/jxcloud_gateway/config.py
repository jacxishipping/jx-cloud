"""Gateway settings from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .security import ApiKeySet, hash_api_key


class ConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class GatewaySettings:
    upstream_url: str
    api_keys: ApiKeySet
    upstream_api_key: str | None = None
    allow_unauthenticated: bool = False
    host: str = "127.0.0.1"
    port: int = 8320
    rate_limit_per_minute: int = 120
    upstream_timeout_seconds: float = 300.0
    connect_timeout_seconds: float = 5.0
    max_request_bytes: int = 2_000_000

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "GatewaySettings":
        values = os.environ if env is None else env
        upstream = values.get("JXCLOUD_GATEWAY_UPSTREAM")
        if not upstream:
            raise ConfigurationError("JXCLOUD_GATEWAY_UPSTREAM is required")
        hashes: list[str] = []
        if values.get("JXCLOUD_API_KEY_HASHES"):
            hashes.extend(values["JXCLOUD_API_KEY_HASHES"].split(","))
        if values.get("JXCLOUD_API_KEY"):
            hashes.append(hash_api_key(values["JXCLOUD_API_KEY"]))
        allow_anonymous = values.get("JXCLOUD_ALLOW_UNAUTHENTICATED") == "1"
        keys = ApiKeySet(hashes)
        if not keys and not allow_anonymous:
            raise ConfigurationError(
                "no API credential configured for the gateway. Set JXCLOUD_API_KEY "
                "(or JXCLOUD_API_KEY_HASHES), or JXCLOUD_ALLOW_UNAUTHENTICATED=1."
            )
        return cls(
            upstream_url=upstream,
            api_keys=keys,
            upstream_api_key=values.get("JXCLOUD_GATEWAY_API_KEY"),
            allow_unauthenticated=allow_anonymous,
            host=values.get("JXCLOUD_GATEWAY_HOST", "127.0.0.1"),
            port=int(values.get("JXCLOUD_GATEWAY_PORT", "8320")),
            rate_limit_per_minute=int(values.get("JXCLOUD_GATEWAY_RATE_LIMIT", "120")),
            upstream_timeout_seconds=float(values.get("JXCLOUD_GATEWAY_TIMEOUT", "300")),
            connect_timeout_seconds=float(values.get("JXCLOUD_GATEWAY_CONNECT_TIMEOUT", "5")),
            max_request_bytes=int(values.get("JXCLOUD_MAX_REQUEST_BYTES", "2000000")),
        )
