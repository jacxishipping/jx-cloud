# Roadmap

This is our own sequencing for making JX Cloud a usable platform. It is not a transcription of
any external specification, and nothing below is claimed as done until it appears in
[IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Phase 1 - Working core (this release, 0.1.0)

- [x] Runtime with hardware-aware engine selection and OpenAI-compatible chat/models/embeddings
- [x] Engine adapters for transformers, llama.cpp, vLLM and SGLang
- [x] Session state machine and measured metrics
- [x] Authenticated, rate-limited streaming gateway
- [x] Rust CLI, Python SDK and Node SDK
- [x] Colab notebook and documentation

## Phase 2 - Make it dependable

- [ ] Run each engine against a real small model on CPU and GPU and record results
- [ ] Add ExLlamaV2 and a second embedding-capable engine
- [ ] Persist sessions, metrics and logs; expose them after restart
- [ ] Multi-model serving with per-model routing and eviction
- [x] Model download/preload (`jxcloud models pull`, `jxcloud-download`, `POST /v1/models/download`)
- [ ] Retries, circuit breaking and upstream health tracking in the gateway
- [ ] Distributed rate limiting (gateway currently keeps counters in memory)

## Phase 3 - Product surface

- [ ] Web dashboard: models, sessions, metrics, logs, keys
- [ ] User/team accounts, per-key quotas and usage accounting
- [ ] OpenAI-compatible tool calling, `n > 1`, logprobs and structured output
- [ ] Model marketplace/registry integration
- [ ] TypeScript types for the Node SDK and an async Python client

## Phase 4 - Operate it

- [ ] Docker images, Compose file, Helm chart and systemd units
- [ ] CI (lint, tests, builds) and signed releases
- [ ] Prometheus metrics, OpenTelemetry traces and structured log shipping
- [ ] TLS termination guidance and hardened deployment profile
- [ ] Load tests with published numbers

## Phase 5 - Scale out

- [ ] Multiple runtimes behind the gateway with load balancing and failover
- [ ] Billing and usage export
- [ ] Plugin API for engines, providers and auth backends
