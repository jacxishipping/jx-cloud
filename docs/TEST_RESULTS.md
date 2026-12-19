# Test results

These are the results of the suites as run in this workspace. They are reproducible with the
commands below; nothing is estimated.

## Summary

| Suite | Command | Result |
| --- | --- | --- |
| Runtime | `cd jx-cloud/runtime; python -m pytest -q` | **64 passed** |
| Gateway | `cd jx-cloud/services/gateway; python -m pytest -q` | **10 passed** |
| CLI (Rust) | `cd jx-cloud/apps/cli; cargo test` | **15 passed** |
| Python SDK | `cd jx-cloud/sdk/python; python -m pytest -q` | **12 passed** |
| Node SDK | `cd jx-cloud/sdk/node; npm test` | **10 passed** |

Total: 111 automated tests.

## Environment

- Windows, PowerShell
- Python 3.15.2
- Node.js 26.13.1
- Rust/Cargo 1.100.1
- No GPU was used, `torch` was not installed, and no model weights were loaded.

## What the suites cover

- **Runtime**: memory estimator formulas, key hashing/verification/masking, session state
  transitions and invalid moves, hardware detection fallbacks, provider detection, configuration
  errors and defaults, and end-to-end HTTP tests against a fake engine: auth failures, model
  listing, chat JSON and SSE, streaming errors, usage omission when unreported, embeddings,
  unsupported features, validation errors, timeouts, runtime snapshot, metrics, sessions, and
  model download (local paths, Hub argument passthrough, error mapping, CLI entry point) against
  a faked Hub client.
- **Gateway**: auth, rate limiting, body-size rejection, proxying of JSON and streamed responses,
  header handling, upstream credential injection, and 502/504 mapping.
- **CLI**: URL joining, SSE line parsing, benchmark statistics, key masking, config round-trips,
  command parsing for `models pull`, and size formatting.
- **Python SDK / Node SDK**: request construction and auth headers, error parsing, chat,
  streaming events, embeddings, model download and sessions against local fake servers.

## What is not covered

- Real inference on a GPU or CPU with actual model weights.
- The Colab notebook (needs a Colab environment and a tunnel account).
- Load, soak or security penetration testing.
- The dashboard, deployment manifests or anything listed in
  [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

Passing tests show the contracts and state machines behave as specified against fakes; they do
not prove that every engine backend produces good generations.
