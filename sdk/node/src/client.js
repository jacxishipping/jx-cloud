const DEFAULT_BASE_URL = "http://127.0.0.1:8310";

export class JXCloudError extends Error {
  constructor(message, { status = null, code = null, type = null, cause } = {}) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "JXCloudError";
    this.status = status;
    this.code = code;
    this.type = type;
  }
}

function errorFromPayload(payload, status, fallback) {
  const error = payload && typeof payload === "object" ? payload.error : null;
  const message =
    error && typeof error === "object" && typeof error.message === "string"
      ? error.message
      : fallback;
  return new JXCloudError(message, {
    status,
    code: error && error.code !== undefined ? String(error.code) : null,
    type: error && error.type !== undefined ? String(error.type) : null,
  });
}

async function* readLines(body) {
  const decoder = new TextDecoder();
  let buffer = "";
  for await (const chunk of body) {
    buffer += decoder.decode(chunk, { stream: true });
    let index;
    while ((index = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, index).replace(/\r$/, "");
      buffer = buffer.slice(index + 1);
      yield line;
    }
  }
  buffer += decoder.decode();
  if (buffer.length > 0) {
    yield buffer.replace(/\r$/, "");
  }
}

export class JXCloudClient {
  constructor({
    baseUrl = DEFAULT_BASE_URL,
    apiKey = null,
    timeoutMs = 300000,
    fetchImpl = globalThis.fetch,
  } = {}) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
  }

  url(path) {
    return `${this.baseUrl}/${String(path).replace(/^\/+/, "")}`;
  }

  headers(extra = {}) {
    const headers = { accept: "application/json", ...extra };
    if (this.apiKey) {
      headers.authorization = `Bearer ${this.apiKey}`;
    }
    return headers;
  }

  signal(signal) {
    const timeout = AbortSignal.timeout(this.timeoutMs);
    return signal ? AbortSignal.any([signal, timeout]) : timeout;
  }

  async request(path, { method = "GET", body, signal } = {}) {
    const init = { method, headers: this.headers(), signal: this.signal(signal) };
    if (body !== undefined) {
      init.headers["content-type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await this.fetchImpl(this.url(path), init);
    } catch (error) {
      throw new JXCloudError(`request failed: ${error.message}`, { cause: error });
    }
    if (!response.ok) {
      const text = await response.text();
      let payload = null;
      try {
        payload = JSON.parse(text);
      } catch {
        // Not JSON; fall through to the raw body.
      }
      throw errorFromPayload(payload, response.status, text.trim().slice(0, 500) || `HTTP ${response.status}`);
    }
    return response;
  }

  async json(path, options) {
    const response = await this.request(path, options);
    return response.json();
  }

  health() {
    return this.json("/health");
  }

  async models() {
    const payload = await this.json("/v1/models");
    return Array.isArray(payload.data) ? payload.data : [];
  }

  downloadModel(model, revision = null) {
    const body = revision === null ? { model } : { model, revision };
    return this.json("/v1/models/download", { method: "POST", body });
  }

  runtime() {
    return this.json("/v1/runtime");
  }

  metrics() {
    return this.json("/v1/metrics");
  }

  chat(model, messages, options = {}) {
    return this.json("/v1/chat/completions", {
      method: "POST",
      body: { model, messages, ...options },
    });
  }

  async *streamChatEvents(model, messages, options = {}) {
    const response = await this.request("/v1/chat/completions", {
      method: "POST",
      body: { model, messages, stream: true, ...options },
    });
    for await (const line of readLines(response.body)) {
      if (!line.startsWith("data:")) continue;
      const payload = line.slice("data:".length).trim();
      if (payload === "[DONE]") return;
      if (!payload) continue;
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk && typeof chunk === "object" && chunk.error) {
        throw errorFromPayload(chunk, response.status, "stream error");
      }
      yield chunk;
    }
  }

  async *streamChat(model, messages, options = {}) {
    for await (const chunk of this.streamChatEvents(model, messages, options)) {
      const content = chunk?.choices?.[0]?.delta?.content;
      if (content) yield content;
    }
  }

  embeddings(model, input, options = {}) {
    return this.json("/v1/embeddings", {
      method: "POST",
      body: { model, input, ...options },
    });
  }

  async sessions() {
    const payload = await this.json("/v1/sessions");
    return Array.isArray(payload.data) ? payload.data : [];
  }

  createSession(model, engine = null) {
    const body = engine === null ? { model } : { model, engine };
    return this.json("/v1/sessions", { method: "POST", body });
  }

  deleteSession(sessionId) {
    return this.json(`/v1/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  }
}
