# Architecture

JX Cloud is split into small services that can run together on one machine or separately. Every
component speaks the same OpenAI-compatible HTTP contract, so a client can point at the runtime
directly or at the gateway without changing anything else.

## Components

| Component | Path | Stack | Role |
| --- | --- | --- | --- |
| Runtime | `runtime/` | Python, FastAPI, uvicorn | Loads a model through an engine adapter and serves the OpenAI-compatible API |
| Gateway | `services/gateway/` | Python, FastAPI, httpx | Authenticates clients, rate limits them, streams requests to a runtime |
| CLI | `apps/cli/` | Rust, clap, reqwest | Operator and developer commands against a runtime or gateway |
| Python SDK | `sdk/python/` | Python, httpx | Sync client for the runtime API |
| Node SDK | `sdk/node/` | Node 20+, fetch | ESM client for the runtime API |
| Colab notebook | `notebooks/` | Jupyter | Runs a runtime and a tunnel on Colab |

## Request flow

```mermaid
flowchart LR
    C[Client<br/>SDK, CLI, OpenAI-compatible app] -->|Bearer key| G[Gateway :8320]
    G -->|Bearer upstream key| R[Runtime :8310]
    C -.->|direct, no gateway| R
    R --> E[Engine adapter<br/>transformers, llama.cpp, vLLM, SGLang]
    E --> M[(Model weights)]
    R --> S[Session registry + state machine]
    R --> X[Metrics collector]
    P[Provider detection] --> R
```

The gateway is optional: it adds a second credential boundary, per-key rate limiting and a single
public entry point, but the runtime's own auth is always enforced. Both services bind to
`127.0.0.1` by default and expect a TLS-terminating proxy or tunnel in front of them when exposed.

## Runtime internals

### Configuration and auth

`Settings.from_env()` reads the environment and fails with `ConfigurationError` when no credential
is configured and unauthenticated access was not explicitly allowed. Keys are accepted either as
plaintext (`JXCLOUD_API_KEY`) or as SHA-256 hashes (`JXCLOUD_API_KEY_HASHES`); plaintext keys are
hashed immediately and never retained. Verification compares hashes in constant time and error
messages never echo the presented key.

The engine named by `JXCLOUD_ENGINE` is resolved through the engine registry when the app is
created, so an unknown engine fails at startup instead of mid-request. If `JXCLOUD_MODEL` (or
`JXCLOUD_MODEL_PATH`) is set, the model is loaded during the app lifespan.

### Hardware and memory estimation

`hardware.detect_hardware()` measures CPU, RAM, swap, disk and GPUs (through torch when it is
installed, otherwise `nvidia-smi`), and records `None` when something cannot be measured rather
than guessing. `memory.estimate_memory()` computes weight, KV-cache and activation overhead from a
`ModelSpec`, and `fits()` applies a 10% safety margin against the detected device memory.

### Engine abstraction

`engines/base.py` defines `InferenceEngine` plus the dataclasses exchanged with the server:
`EngineCapabilities`, `LoadedModelInfo`, `GenerationParams`, `GenerationResult` and
`GenerationChunk`. Four adapters implement it:

- `transformers` - broad compatibility, CPU or GPU, optional 4/8-bit quantization
- `llama.cpp` - GGUF files through `llama-cpp-python`
- `vLLM` - high-throughput GPU serving
- `SGLang` - high-throughput GPU serving

Heavy dependencies are imported lazily inside methods, so the runtime starts and reports honest
errors on machines where torch or vLLM is absent. Engines that cannot do something (for example
embeddings) raise `UnsupportedFeature`; the API maps that to a clear client error instead of
returning fabricated output.

### Model store

`model_store.download_model()` prefetches weights without loading them. A local filesystem path is
returned as-is; anything else is a Hugging Face Hub repo id fetched with
`huggingface_hub.snapshot_download()` into `JXCLOUD_MODEL_DIR` (the Hub cache directory; unset uses
the default cache). The Hub client is imported lazily, so the runtime works without the optional
`download` extra and reports `DownloadUnavailable` when it is missing. `POST /v1/models/download`
runs the blocking download in a worker thread and deliberately has no request timeout, and the
`jxcloud-download` console script exposes the same function to a shell.

### Sessions and the state machine

A `SessionManager` tracks `Session` objects (`id`, `model`, `engine`, `state`, timestamps,
`error`). Runtime state is one of twelve values:

`DISCONNECTED`, `CONNECTING`, `INITIALIZING`, `DOWNLOADING`, `LOADING_MODEL`, `READY`, `BUSY`,
`DEGRADED`, `RECONNECTING`, `STOPPING`, `STOPPED`, `FAILED`.

`TRANSITIONS` is the only authority on legal moves; `RuntimeService` transitions through it and
marks the active session's state alongside. This release serves one loaded model per process:
`create_session` loads the model if none is loaded and rejects a request for a different model
(`ModelMismatch`) rather than silently swapping weights under an in-flight request.

### Metrics

`MetricsCollector` records request counts, time to first token, total latency, completion tokens
and tokens per second, guarded by a lock. Values that were not measured are reported as `null`,
and token usage is omitted entirely when the engine does not report it. There are no synthetic
numbers.

### Providers

`providers.detect_providers()` reports `local` (always) and `colab` (when `COLAB_RELEASE_TAG` or
`COLAB_GPU` is present), each with a configured URL and notes. A provider only describes where a
runtime is reachable; opening a tunnel and starting the runtime are operator actions.

## Gateway internals

`GatewaySettings.from_env()` requires `JXCLOUD_GATEWAY_UPSTREAM`. The app authenticates the same
`Bearer` keys as the runtime, applies a fixed-window per-key rate limit, enforces a request-size
limit, and proxies with `httpx`. Responses are relayed with `aiter_raw` so streaming and
`content-encoding` survive; hop-by-hop headers are stripped and an upstream credential can be
injected with `JXCLOUD_GATEWAY_API_KEY`. Upstream connection failures become `502
upstream_unavailable`, timeouts become `504 upstream_timeout`, and the OpenAI error envelope is
preserved.

## Clients

The Rust CLI keeps `config.json` in `~/.jxcloud` (or `JXCLOUD_HOME`), supports SSE streaming, and
includes a benchmark command that reports mean/min/max/p50 latency and tokens per second. The
Python and Node SDKs mirror the HTTP API, expose streaming iterators, and accept an injected
transport/server for tests.

## Extension points

- Add an engine: subclass `InferenceEngine`, decorate with `@register`, and implement the
  methods in `engines/base.py`.
- Add a provider: subclass `Provider` in `providers.py` and add it to `provider_types()`.
- Add an SDK: follow the endpoint table in the [README](../README.md).
