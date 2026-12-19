"""Model store tests. No network access: the Hub client is always faked."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from jxcloud_runtime import model_store
from jxcloud_runtime.model_store import (
    DownloadError,
    DownloadResult,
    DownloadUnavailable,
    download_model,
    human_size,
    main,
)


def test_human_size_uses_decimal_units() -> None:
    assert human_size(0) == "0 B"
    assert human_size(999) == "999 B"
    assert human_size(1_000) == "1.0 KB"
    assert human_size(1_500_000) == "1.5 MB"
    assert human_size(2_000_000_000) == "2.0 GB"


def test_human_size_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        human_size(-1)


def test_local_directory_is_returned_without_downloading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "weights.bin").write_bytes(b"x" * 10)

    def fail_import() -> Any:
        raise AssertionError("a local path must not touch the Hub client")

    monkeypatch.setattr(model_store, "_load_snapshot_download", fail_import)

    result = download_model(str(tmp_path))

    assert result.local is True
    assert result.path == str(tmp_path.resolve())
    assert result.size_bytes == 12


def test_local_file_reports_file_size(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x" * 7)

    result = download_model(str(model))

    assert result.local is True
    assert result.path == str(model.resolve())
    assert result.size_bytes == 7


def test_empty_model_is_rejected() -> None:
    with pytest.raises(DownloadError, match="must not be empty"):
        download_model("  ")


def test_download_passes_cache_dir_and_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "models--org--name" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(b"x" * 20)
    captured: dict[str, Any] = {}

    def fake_snapshot_download(**kwargs: Any) -> str:
        captured.update(kwargs)
        return str(snapshot)

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setattr(model_store, "_load_snapshot_download", lambda: fake_snapshot_download)

    result = download_model(
        "org/name", revision="v1", cache_dir=str(tmp_path / "cache")
    )

    assert captured == {
        "repo_id": "org/name",
        "revision": "v1",
        "cache_dir": str(tmp_path / "cache"),
        "token": "hf_test_token",
    }
    assert result.local is False
    assert result.path == str(snapshot.resolve())
    assert result.size_bytes == 20
    assert result.revision == "v1"
    assert result.to_dict()["model"] == "org/name"


def test_download_without_hub_client_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> Any:
        raise DownloadUnavailable("huggingface_hub is not installed")

    monkeypatch.setattr(model_store, "_load_snapshot_download", unavailable)

    with pytest.raises(DownloadUnavailable, match="huggingface_hub is not installed"):
        download_model("org/name")


def test_hub_errors_become_download_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> Any:
        def snapshot_download(**kwargs: Any) -> str:
            raise RuntimeError("repository not found")

        return snapshot_download

    monkeypatch.setattr(model_store, "_load_snapshot_download", broken)

    with pytest.raises(DownloadError, match="could not download 'org/name'"):
        download_model("org/name")


def test_cli_prints_the_resolved_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        model_store,
        "download_model",
        lambda *args, **kwargs: DownloadResult(
            model="org/name", path="/models/name", size_bytes=2048
        ),
    )

    assert main(["org/name"]) == 0
    assert "org/name -> /models/name (2.0 KB)" in capsys.readouterr().out


def test_cli_reports_download_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*args: Any, **kwargs: Any) -> DownloadResult:
        raise DownloadError("no network")

    monkeypatch.setattr(model_store, "download_model", fail)

    assert main(["org/name"]) == 1
    assert "error: no network" in capsys.readouterr().err
