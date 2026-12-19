from jxcloud_runtime.providers import (
    ColabProvider,
    LocalProvider,
    detect_providers,
    provider_types,
)


def test_local_provider_is_always_available():
    info = LocalProvider({}).describe()
    assert info.detected is True
    assert info.runtime_url == "http://127.0.0.1:8310"


def test_local_provider_honors_override():
    info = LocalProvider({"JXCLOUD_LOCAL_URL": "http://127.0.0.1:9000/"}).describe()
    assert info.runtime_url == "http://127.0.0.1:9000"


def test_colab_provider_is_not_detected_outside_colab():
    info = ColabProvider({}).describe()
    assert info.detected is False
    assert info.runtime_url is None
    assert info.notes == ()


def test_colab_provider_without_tunnel_is_honest():
    info = ColabProvider({"COLAB_RELEASE_TAG": "2024-01"}).describe()
    assert info.detected is True
    assert info.runtime_url is None
    assert any("JXCLOUD_COLAB_URL" in note for note in info.notes)


def test_colab_provider_with_tunnel():
    info = ColabProvider(
        {"COLAB_GPU": "0", "JXCLOUD_COLAB_URL": "https://example.ngrok-free.app/"}
    ).describe()
    assert info.detected is True
    assert info.runtime_url == "https://example.ngrok-free.app"


def test_detect_providers_reports_every_provider():
    infos = detect_providers({})
    assert [info.name for info in infos] == ["local", "colab"]
    payload = infos[0].to_dict()
    assert payload["name"] == "local"
    assert payload["notes"] == ["The runtime runs on this machine."]
    assert len(provider_types()) == 2
