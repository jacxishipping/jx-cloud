"""Run the runtime server: ``python -m jxcloud_runtime``."""

from __future__ import annotations

import logging

import uvicorn

from .config import Settings
from .server.app import create_app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
