"""Model store: resolve local weights or fetch them from the Hugging Face Hub.

Engines already fetch weights when they load a model. This module adds an
explicit prefetch step (API, CLI and ``jxcloud-download``) and a predictable
answer to "where do the weights live?".

Downloads need ``huggingface_hub``, which is an optional extra:

    python -m pip install "jxcloud-runtime[download]"
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class DownloadError(RuntimeError):
    """The model could not be resolved or fetched."""


class DownloadUnavailable(DownloadError):
    """The Hugging Face Hub client is not installed."""


@dataclass(frozen=True)
class DownloadResult:
    model: str
    path: str
    size_bytes: int
    revision: str | None = None
    local: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "revision": self.revision,
            "local": self.local,
        }


def human_size(size: int) -> str:
    """Format a byte count with decimal units, e.g. ``1.5 GB``."""
    if size < 0:
        raise ValueError("size must not be negative")
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1000
    raise AssertionError("unreachable")


def _path_size(path: Path) -> int:
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for entry in path.rglob("*"):
        if not entry.is_file():
            continue
        try:
            total += entry.stat().st_size
        except OSError:
            # A broken symlink or a file removed mid-walk should not fail a
            # download that otherwise succeeded.
            continue
    return total


def _hub_token(token: str | None = None) -> str | None:
    return token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _load_snapshot_download() -> Callable[..., str]:
    """Import the Hub client lazily so the runtime has no hard dependency."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise DownloadUnavailable(
            "huggingface_hub is not installed. Install it with: "
            'python -m pip install "jxcloud-runtime[download]"'
        ) from exc
    return snapshot_download


def download_model(
    model: str,
    *,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | None = None,
) -> DownloadResult:
    """Return the local path for ``model``, downloading it if necessary.

    ``model`` is either a local path (returned as-is) or a Hub repository id
    such as ``meta-llama/Llama-3-8B-Instruct``. Hub downloads land in the
    Hugging Face cache (or ``cache_dir`` when given) and are reused on the next
    call.
    """
    if not model.strip():
        raise DownloadError("model must not be empty")

    candidate = Path(model).expanduser()
    if candidate.exists():
        return DownloadResult(
            model=model,
            path=str(candidate.resolve()),
            size_bytes=_path_size(candidate),
            revision=revision,
            local=True,
        )

    snapshot_download = _load_snapshot_download()
    try:
        location = snapshot_download(
            repo_id=model,
            revision=revision,
            cache_dir=cache_dir,
            token=_hub_token(token),
        )
    except Exception as exc:  # noqa: BLE001 - the Hub raises many exception types
        raise DownloadError(f"could not download {model!r}: {exc}") from exc

    path = Path(location)
    return DownloadResult(
        model=model,
        path=str(path.resolve()),
        size_bytes=_path_size(path),
        revision=revision,
        local=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jxcloud-download",
        description="Prefetch model weights into the local model store.",
    )
    parser.add_argument("model", help="Hub repository id, or a local path")
    parser.add_argument("--revision", default=None, help="Branch, tag or commit")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("JXCLOUD_MODEL_DIR"),
        help="Model cache directory (default: JXCLOUD_MODEL_DIR or the Hugging Face cache)",
    )
    args = parser.parse_args(argv)
    try:
        result = download_model(args.model, revision=args.revision, cache_dir=args.cache_dir)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{result.model} -> {result.path} ({human_size(result.size_bytes)})")
    return 0


if __name__ == "__main__":  # pragma: no cover - thin CLI wrapper
    raise SystemExit(main())
