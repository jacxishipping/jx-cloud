from __future__ import annotations

import pytest

from jxcloud_gateway.config import GatewaySettings
from jxcloud_gateway.security import ApiKeySet, hash_api_key

TEST_KEY = "jx_" + "b" * 40


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_KEY}"}


@pytest.fixture
def settings() -> GatewaySettings:
    return GatewaySettings(
        upstream_url="http://runtime.test:8321",
        api_keys=ApiKeySet([hash_api_key(TEST_KEY)]),
        upstream_api_key="upstream-secret",
    )
