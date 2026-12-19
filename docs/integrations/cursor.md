# Using JX Cloud with Cursor

Cursor can send chat requests to an OpenAI-compatible endpoint by overriding the OpenAI base URL.

## 1. Start a model in JX Cloud

```powershell
$env:JXCLOUD_API_KEY = "jx_your_key"
$env:JXCLOUD_ENGINE = "transformers"
$env:JXCLOUD_MODEL = "sshleifer/tiny-gpt2"
python -m jxcloud_runtime
```

Get the model id:

```powershell
curl -H "Authorization: Bearer $env:JXCLOUD_API_KEY" http://127.0.0.1:8310/v1/models
```

## 2. Configure Cursor

1. Open Cursor Settings, then **Models**.
2. Under OpenAI, paste the JX Cloud key as the OpenAI API key.
3. Enable **Override OpenAI Base URL** and enter `http://127.0.0.1:8310/v1`.
4. Add a custom model whose name is the id reported by `/v1/models`, then select it.

## 3. Verify

Send a chat message with the custom model selected. If it fails:

- `401` - the key does not match the runtime.
- Model not found - the custom model name does not match the loaded model id.
- Connection refused - the runtime is not running on 8310.

## Caveats

- Cursor's own hosted features (Tab completion, some agent modes, embeddings-based indexing) use
  Cursor's models and do not route through your base URL; only requests that go through the
  OpenAI-compatible provider will reach JX Cloud.
- JX Cloud does not support tool calling, so Cursor's agentic modes will be limited.
- If Cursor refuses a plain-HTTP or localhost URL, expose the runtime through the gateway and a
  TLS tunnel (`https://.../v1`).
- The model must already be loaded; `/v1/models` is empty otherwise.
