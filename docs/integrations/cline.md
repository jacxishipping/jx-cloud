# Using JX Cloud with Cline (VS Code)

Cline has a built-in "OpenAI Compatible" provider, which is the right way to connect it to JX
Cloud.

## 1. Start a model in JX Cloud

```powershell
$env:JXCLOUD_API_KEY = "jx_your_key"
$env:JXCLOUD_ENGINE = "transformers"
$env:JXCLOUD_MODEL = "sshleifer/tiny-gpt2"
python -m jxcloud_runtime
```

Find the model id:

```powershell
curl -H "Authorization: Bearer $env:JXCLOUD_API_KEY" http://127.0.0.1:8310/v1/models
```

## 2. Configure Cline

Open the Cline settings in VS Code and set:

| Field | Value |
| --- | --- |
| API Provider | OpenAI Compatible |
| Base URL | `http://127.0.0.1:8310/v1` |
| API Key | your `jx_` key |
| Model ID | the id reported by `/v1/models` |

Keep the `/v1` suffix on the base URL.

## 3. Verify

Send a prompt. Common failures:

- `401` - wrong key.
- Model not found - the Model ID differs from the loaded model.
- Connection refused - the runtime is not running, or the port is not 8310.

## Caveats

- Cline's agent features rely on tool calling; JX Cloud rejects tool requests, so Cline works as a
  chat client but its autonomous editing loop will not function fully.
- For remote use, put the runtime behind the gateway and a TLS tunnel, and use the tunnel's
  `https://` URL with `/v1` appended.
