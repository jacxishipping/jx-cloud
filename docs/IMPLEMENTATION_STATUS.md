# Implementation status

Last updated for `0.1.0`. Statuses mean: **Implemented** = built and covered by tests;
**Partial** = works for the stated cases but has real gaps; **Not implemented** = absent.

## Scoreboard

| Area | Status | What exists | What is missing |
| --- | --- | --- | --- |
| Runtime core | Implemented | Hardware detection, memory estimator, auth, 12-state session machine, metrics, providers | Persistence across restarts, multi-model serving |
| Engine adapters | Partial | transformers, llama.cpp, vLLM, SGLang | ExLlamaV2; no real GPU/model run to validate them here |
| OpenAI-compatible API | Partial | `/v1/chat/completions` (JSON + SSE), `/v1/models`, `/v1/models/download`, `/v1/embeddings`, health, runtime, metrics, sessions | Legacy `/v1/completions` (501), tool calling, `n > 1`, logprobs, `response_format`, penalties, images/audio/moderations |
| Gateway | Implemented | Auth, rate limit, body limit, streaming proxy, upstream error mapping | TLS termination, distributed rate limiting, retries/circuit breaking |
| CLI | Implemented | login/logout/config, health, models (list + pull), hardware, runtime, sessions, chat (+ stream), benchmark | Shell completion, logs commands |
| Python SDK | Implemented | Health, models, model download, runtime, metrics, chat, streaming, embeddings, sessions | Async client, retries |
| Node SDK | Implemented | Same surface as the Python SDK | TypeScript types, retries |
| Colab notebook | Partial | Stages 1-7 plus optional model prefetch (hardware, install, key, download, start, tunnel, connect, benchmark) | Not executed on Colab here |
| Dashboard | Not implemented | - | Any web UI |
| Deployment | Not implemented | - | Dockerfiles, CI, Helm/systemd units |
| Observability | Partial | In-memory `/v1/metrics`, structured logging | Persistence, Prometheus/OpenTelemetry export, tracing |
| Multi-tenancy | Not implemented | - | Users, teams, quotas, billing |
| Provider integrations | Partial | Local + Colab detection and URL hints | Automatic tunnel provisioning, provider accounts/OAuth |

## API compatibility detail

Supported chat parameters: `model`, `messages`, `temperature`, `top_p`, `max_tokens`,
`max_completion_tokens`, `stop`, `stream`. Everything else in the request schema is either
rejected with an OpenAI-style `400 unsupported_feature` error or ignored by being absent.

## Spec areas that were deliberately scoped down

- The specification describes a dashboard, model marketplace, billing and a multi-language SDK
  set. None of those are in this release.
- Engine adapters implement the shared contract and the real backend calls, but no model weights
  were available in this environment, so generation paths have not been run end to end here.
- The Colab notebook wires up a runtime and a tunnel. Model prefetch is an optional stage; no model is bundled.
