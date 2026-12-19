"""Errors raised by the JX Cloud SDK."""


class JXCloudError(Exception):
    """An error returned by a JX Cloud runtime, gateway, or network layer."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        code: str | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.error_type = error_type


class JXCloudConnectionError(JXCloudError):
    """The runtime could not be reached."""
