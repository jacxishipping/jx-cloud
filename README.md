# JX Cloud

A self-hosted, hardware-aware AI inference runtime with an OpenAI-compatible API, an
authenticated gateway, a CLI and SDKs. It is meant to run wherever a model fits - a workstation,
a GPU server or a Google Colab notebook - and to be reachable from standard OpenAI clients.

This is an early implementation (`0.1.0`): the runtime, gateway, CLI and SDKs work and are tested,
but many things in a full inference platform (dashboard, persistence, billing, deployment
manifests) are not built yet. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) is the
honest scoreboard, and [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) lists what does not
work. This directory is self-contained; it does not depend on the application in the parent
repository.

## Layout

```
jx-cloud/
  runtime/          FastAPI inference runtime (jxcloud_runtime)
  services/gateway/ Auth, rate limiting and streaming proxy in front of a runtime
  apps/cli/         Rust CLI (jxcloud)
  sdk/python/       Python SDK (jxcloud-sdk)
  sdk/node/         Node SDK (@jxcloud/sdk)
  notebooks/        Google Colab notebook (stages 1-7)
  docs/             Architecture, roadmap, status, limitations, integrations
```

## Quick start

### Runtime

```powershell
cd jx-cloud\runtime
python -m pip install -e ".[dev]"
$env:JXCLOUD_API_KEY = "jx_your_key_here"
# Optional: load a model at startup
# $env:JXCLOUD_MODEL = "hf-internal-testing/tiny-random-gpt2"
python -m jxcloud_runtime
```

It listens on `http://127.0.0.1:8310` and refuses to start without a credential unless
`JXCLOUD_ALLOW_UNAUTHENTICATED=1` is set for local development. See
[.env.example](.env.example) for every setting.

### CLI

```powershell
cd jx-cloud\apps\cli
cargo build --release
.\target\release\jxcloud.exe login --url http://127.0.0.1:8310 --api-key jx_your_key_here
.\target\release\jxcloud.exe health
.\target\release\jxcloud.exe runtime
```

### Python SDK

```python
from jxcloud_sdk import JXCloud

with JXCloud("http://127.0.0.1:8310", api_key="jx_your_key_here") as client:
    print(client.health())
```

### Downloading models

Weights are fetched on demand into the Hugging Face cache (`JXCLOUD_MODEL_DIR` overrides it).
Prefetch them before starting the runtime:

```powershell
cd jx-cloud\runtime
python -m pip install -e ".[download]"
jxcloud-download Qwen/Qwen2.5-0.5B-Instruct
# or, with the CLI: jxcloud models pull Qwen/Qwen2.5-0.5B-Instruct
```

`POST /v1/models/download` does the same over HTTP (`{"model": "...", "revision": "..."}`) and
returns the resolved snapshot path and size. Set `HF_TOKEN` for gated repositories.

### Gateway

```powershell
cd jx-cloud\services\gateway
python -m pip install -e ".[test]"
$env:JXCLOUD_GATEWAY_UPSTREAM = "http://127.0.0.1:8310"
$env:JXCLOUD_API_KEY = "jx_gateway_key"
python -m jxcloud_gateway
```

The gateway listens on `http://127.0.0.1:8320`, authenticates clients, rate limits them, and
streams responses from the runtime.

### Google Colab

[notebooks/jx_cloud_colab.ipynb](notebooks/jx_cloud_colab.ipynb) walks through hardware check,
install, key configuration, an optional model prefetch, starting the runtime, opening a tunnel and
benchmarking. It needs your own ngrok token (or a Cloudflare quick tunnel).

## API surface

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/health` | Public liveness |
| GET | `/v1/health` | Readiness, state, engine and model |
| GET | `/v1/models`, `/v1/models/{id}` | Loaded model |
| POST | `/v1/models/download` | Prefetch weights into the model cache |
| POST | `/v1/chat/completions` | JSON and SSE streaming |
| POST | `/v1/completions` | Returns 501; use chat completions |
| POST | `/v1/embeddings` | When the engine supports embeddings |
| GET | `/v1/runtime` | Hardware, providers, engine capabilities, sessions |
| GET | `/v1/metrics` | Measured latencies and token counts |
| GET/POST | `/v1/sessions`, `DELETE /v1/sessions/{id}` | Session management |

All `/v1` routes require `Authorization: Bearer <key>`.

## Tests

| Suite | Command | Result |
| --- | --- | --- |
| Runtime | `cd runtime; python -m pytest -q` | 64 passed |
| Gateway | `cd services/gateway; python -m pytest -q` | 10 passed |
| CLI (Rust) | `cd apps/cli; cargo test` | 15 passed |
| Python SDK | `cd sdk/python; python -m pytest -q` | 12 passed |
| Node SDK | `cd sdk/node; npm test` | 10 passed |

These suites cover the runtime state machine, API contracts, auth, gateway proxying and SDK
clients against fakes and in-process servers. They do **not** prove real model inference: no GPU
or model weights were exercised while building this. Details in
[docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - components and request flow
- [ROADMAP.md](docs/ROADMAP.md) - what exists and what is planned
- [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) - per-area status
- [TEST_RESULTS.md](docs/TEST_RESULTS.md) - what was run and what it covers
- [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) - what does not work
- [CHANGELOG.md](CHANGELOG.md)
- Integrations: [VS Code + Continue](docs/integrations/vscode-continue.md),
  [Cline](docs/integrations/cline.md), [Cursor](docs/integrations/cursor.md)

## License

No license has been chosen for this directory yet; treat it as all rights reserved until one is
added.
