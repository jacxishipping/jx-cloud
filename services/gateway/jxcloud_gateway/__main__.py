"""Run the gateway: python -m jxcloud_gateway"""

from __future__ import annotations

import uvicorn

from .app import create_gateway_app
from .config import GatewaySettings


def main() -> None:
    settings = GatewaySettings.from_env()
    uvicorn.run(create_gateway_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
