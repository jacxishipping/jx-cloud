"""Where a runtime is hosted.

Providers only *describe* reachability. Starting the runtime and any tunnel is
done by the operator (the Colab notebook or a local process), so nothing here
pretends to open a tunnel or invent a public URL.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_LOCAL_URL = "http://127.0.0.1:8310"


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    detected: bool
    runtime_url: str | None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "detected": self.detected,
            "runtime_url": self.runtime_url,
            "notes": list(self.notes),
        }


class Provider(ABC):
    name: str

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._env: Mapping[str, str] = os.environ if environ is None else environ

    @abstractmethod
    def detect(self) -> bool:
        """Whether this provider's environment is present."""

    @abstractmethod
    def runtime_url(self) -> str | None:
        """Configured runtime URL, or None when it is not known."""

    def notes(self) -> tuple[str, ...]:
        return ()

    def describe(self) -> ProviderInfo:
        detected = self.detect()
        return ProviderInfo(
            name=self.name,
            detected=detected,
            runtime_url=self.runtime_url() if detected else None,
            notes=self.notes() if detected else (),
        )


class LocalProvider(Provider):
    name = "local"

    def detect(self) -> bool:
        return True

    def runtime_url(self) -> str:
        return self._env.get("JXCLOUD_LOCAL_URL", DEFAULT_LOCAL_URL).rstrip("/")

    def notes(self) -> tuple[str, ...]:
        return ("The runtime runs on this machine.",)


class ColabProvider(Provider):
    name = "colab"

    def detect(self) -> bool:
        return "COLAB_RELEASE_TAG" in self._env or "COLAB_GPU" in self._env

    def runtime_url(self) -> str | None:
        url = self._env.get("JXCLOUD_COLAB_URL", "").strip()
        return url.rstrip("/") or None

    def notes(self) -> tuple[str, ...]:
        notes = ["A Colab runtime was detected."]
        if self.runtime_url() is None:
            notes.append(
                "Set JXCLOUD_COLAB_URL to the public tunnel URL (ngrok or cloudflared) "
                "to connect from outside Colab."
            )
        else:
            notes.append("The runtime is reachable through the configured tunnel URL.")
        notes.append(
            "The runtime itself must be started inside the notebook; this provider only "
            "reports where it can be reached."
        )
        return tuple(notes)


def provider_types() -> tuple[type[Provider], ...]:
    return (LocalProvider, ColabProvider)


def detect_providers(environ: Mapping[str, str] | None = None) -> list[ProviderInfo]:
    return [provider(environ).describe() for provider in provider_types()]
