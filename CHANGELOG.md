# Changelog

## Unreleased

### Added

- **Model download**: `POST /v1/models/download` (with `JXCLOUD_MODEL_DIR` as the Hub cache
  directory), the `jxcloud-download` console script, `jxcloud models pull` in the Rust CLI, and
  `download_model` / `downloadModel` in the Python and Node SDKs. Weights are fetched with
  `huggingface_hub` through the optional `download` extra; local model paths need no download.

## 0.1.0

Initial implementation.

### Added

- **Runtime** (`jxcloud_runtime`): hardware, memory, auth, session state machine, metrics and
  engine registry; OpenAI-compatible FastAPI server with chat completions (JSON and SSE),
  models, embeddings, runtime snapshot, metrics and session endpoints.
- **Engine adapters**: Transformers, llama.cpp, vLLM and SGLang, imported lazily with explicit
  `EngineUnavailable` / `UnsupportedFeature` errors when a backend is missing.
- **Providers**: local and Colab detection reported by `/v1/runtime`. A provider describes where
  a runtime is reachable; it does not open tunnels.
- **Gateway** (`jxcloud_gateway`): API-key authentication, per-key rate limiting, body-size
  limits and a streaming reverse proxy with upstream error mapping.
- **CLI** (`jxcloud`, Rust): `login`, `logout`, `config`, `health`, `models`, `hardware`,
  `runtime`, `sessions`, `chat` (with `--stream`) and `benchmark`.
- **Python SDK** (`jxcloud-sdk`) and **Node SDK** (`@jxcloud/sdk`): health, models, runtime,
  metrics, chat, chat streaming, embeddings and sessions.
- **Colab notebook** with stages 1-7.
- Configuration example (`.env.example`) and documentation.

### Known gaps

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md). In short: no dashboard, no
persistence, no deployment manifests, no real-model or GPU validation in this environment, and
inference depends on engine backends and model weights supplied by the operator.
