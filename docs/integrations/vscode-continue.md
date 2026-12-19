# Using JX Cloud with Continue (VS Code / JetBrains)

[Continue](https://continue.dev) can talk to any OpenAI-compatible endpoint, so it works with JX
Cloud directly.

## 1. Start a model in JX Cloud

```powershell
$env:JXCLOUD_API_KEY = "jx_your_key"
$env:JXCLOUD_ENGINE = "transformers"
$env:JXCLOUD_MODEL = "sshleifer/tiny-gpt2"
python -m jxcloud_runtime
```

Confirm the model id the runtime reports (nothing is listed until a model is loaded):

```powershell
curl -H "Authorization: Bearer $env:JXCLOUD_API_KEY" http://127.0.0.1:8310/v1/models
```

Use the `id` from that response as the model name below.

## 2. Configure Continue

Continue reads `config.yaml` (or the older `config.json`) from `~/.continue`. A minimal YAML setup:

```yaml
name: jx-cloud
version: 1.0.0
schema: v1
models:
  - name: JX Cloud
    provider: openai
    model: sshleifer/tiny-gpt2
    apiBase: http://127.0.0.1:8310/v1
    apiKey: jx_your_key
    roles:
      - chat
      - edit
      - apply
```

The equivalent `config.json` entry:

```json
{
  "models": [
    {
      "title": "JX Cloud",
      "provider": "openai",
      "model": "sshleifer/tiny-gpt2",
      "apiBase": "http://127.0.0.1:8310/v1",
      "apiKey": "jx_your_key"
    }
  ]
}
```

Keep the `/v1` suffix on `apiBase`; Continue appends `/chat/completions` itself.

## 3. Verify

Open Continue and send a message. If it fails:

- `401` - the key does not match `JXCLOUD_API_KEY` on the runtime.
- `404` or a model error - the `model` value does not match the loaded model id.
- Connection refused - the runtime is not running on port 8310.

## Caveats

- JX Cloud does not support tool calling, so Continue's agentic features degrade to plain chat.
- Streaming works; very long prompts are limited by the model's context window, not by JX Cloud.
- Exposing the runtime beyond localhost requires the gateway or a TLS tunnel; see
  [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md).
