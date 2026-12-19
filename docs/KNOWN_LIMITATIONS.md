# Known limitations

Everything here is a real gap in `0.1.0`, not a placeholder for something that works.

## Inference

- No engine has been exercised with real model weights in this workspace. The adapters implement
  the shared engine contract and the backend calls, but generation quality and throughput are
  unverified.
- ExLlamaV2 is not implemented. vLLM and SGLang require a supported GPU and their own install
  steps; on a machine without them the runtime reports a clear error.
- The process serves one model at a time. Creating a session for a different model while one is
  loaded is rejected rather than swapping weights.
- Quantization support depends on the engine (transformers supports 4/8-bit via bitsandbytes;
  llama.cpp uses GGUF quantization). The memory estimator is an approximation, not a guarantee.
- Embeddings only work if the selected engine implements them.
- A client disconnect does not cancel generation: the engine runs the request to completion in
  its worker thread.

## Models

- Downloading needs the optional `download` extra (`pip install -e ".[download]"`). Without it
  `POST /v1/models/download` returns `503 download_unavailable` and `jxcloud-download` exits
  with an install hint. Local model paths never need it.
- Only whole Hugging Face Hub repository snapshots are fetched. Single-file downloads (for
  example one GGUF file) are not supported; point `JXCLOUD_MODEL_PATH` at a local file instead.
- Downloads are synchronous and report no progress: the request stays open until the snapshot
  completes, and an interrupted download leaves Hub cache bookkeeping to clean up on retry.
- `JXCLOUD_MODEL_DIR` is the Hub cache directory, not a flat models folder, so snapshots land
  under a `models--<org>--<name>` tree. The download response returns the resolved path.

## API

- `/v1/completions` returns `501 not_implemented`; use `/v1/chat/completions` with a user message.
- Not supported in chat: tool calling, `n > 1`, logprobs, `response_format`, presence/frequency
  penalties. They are rejected with an explicit error rather than silently ignored.
- No images, audio, moderation or files endpoints.
- Sessions and metrics are in memory and disappear on restart.

## Security

- The runtime and gateway speak plain HTTP. There is no TLS termination of their own; put them
  behind a TLS proxy or tunnel. An API key sent over plaintext HTTP to a remote host can be
  intercepted.
- Authentication is a shared key set with no users, roles, scopes or per-key quotas. Key rotation
  happens by editing the environment and restarting.
- The CLI stores the API key in plaintext in `~/.jxcloud/config.json` and only masks it in output.
- Rate limiting in the gateway is a fixed window per key, held in process memory: it resets on
  restart and is not shared between replicas.
- Request logs should not contain prompts or keys; review any proxy or tunnel logs before
  exposing a deployment.

## Platform

- No dashboard, model marketplace, billing or multi-tenancy.
- No Docker images, Compose file, Helm chart, systemd units or CI pipeline.
- Observability is limited to in-memory metrics and logging; there is no Prometheus/OpenTelemetry
  export or tracing.
- The gateway has no retries, circuit breaking or upstream health tracking.
- Provider support only detects the environment and reads configured URLs; it does not create
  tunnels or manage provider accounts.
- The Colab notebook has not been run on Colab, and the tunnel URL it produces is temporary; you
  must paste it into `JXCLOUD_COLAB_URL` (or use it directly) and restart the tunnel when it
  expires.
- Only Windows was used for development; Linux and macOS are untested. Python 3.11+ is declared
  but only Python 3.15 was tested.
- The SDKs are synchronous, do not retry, and the Node SDK ships JavaScript without TypeScript
  declarations.
