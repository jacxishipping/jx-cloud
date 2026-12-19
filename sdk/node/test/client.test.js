import assert from "node:assert/strict";
import { createServer } from "node:http";
import { test } from "node:test";

import { JXCloudClient, JXCloudError } from "../src/index.js";

async function withServer(handler, run) {
  const server = createServer(handler);
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    await run(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

async function readBody(request) {
  const chunks = [];
  for await (const chunk of request) chunks.push(chunk);
  return JSON.parse(Buffer.concat(chunks).toString() || "null");
}

function json(response, status, payload) {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(payload));
}

function sse(response, ...chunks) {
  response.writeHead(200, { "content-type": "text/event-stream" });
  for (const chunk of chunks) {
    response.write(`data: ${typeof chunk === "string" ? chunk : JSON.stringify(chunk)}\n\n`);
  }
  response.end();
}

test("health sends the bearer token and returns JSON", async () => {
  await withServer(
    (request, response) => {
      assert.equal(request.url, "/health");
      assert.equal(request.headers.authorization, "Bearer jx_test");
      json(response, 200, { status: "ok" });
    },
    async (url) => {
      const client = new JXCloudClient({ baseUrl: `${url}/`, apiKey: "jx_test" });
      assert.deepEqual(await client.health(), { status: "ok" });
      assert.equal(client.baseUrl, url);
    },
  );
});

test("models unwraps the data list", async () => {
  await withServer(
    (request, response) => json(response, 200, { object: "list", data: [{ id: "m" }] }),
    async (url) => {
      assert.deepEqual(await new JXCloudClient({ baseUrl: url }).models(), [{ id: "m" }]);
    },
  );
});

test("chat posts model, messages and options", async () => {
  await withServer(
    async (request, response) => {
      assert.equal(request.url, "/v1/chat/completions");
      assert.deepEqual(await readBody(request), {
        model: "m",
        messages: [{ role: "user", content: "hi" }],
        max_tokens: 4,
      });
      json(response, 200, { choices: [{ message: { content: "hello" } }] });
    },
    async (url) => {
      const result = await new JXCloudClient({ baseUrl: url }).chat(
        "m",
        [{ role: "user", content: "hi" }],
        { max_tokens: 4 },
      );
      assert.equal(result.choices[0].message.content, "hello");
    },
  );
});

test("streamChat yields only content deltas", async () => {
  await withServer(
    async (request, response) => {
      assert.equal((await readBody(request)).stream, true);
      sse(
        response,
        { choices: [{ delta: { role: "assistant" } }] },
        { choices: [{ delta: { content: "Hel" } }] },
        { choices: [{ delta: { content: "lo" } }] },
        { choices: [{ delta: {}, finish_reason: "stop" }] },
        "[DONE]",
      );
    },
    async (url) => {
      let text = "";
      for await (const delta of new JXCloudClient({ baseUrl: url }).streamChat("m", [
        { role: "user", content: "hi" },
      ])) {
        text += delta;
      }
      assert.equal(text, "Hello");
    },
  );
});

test("streamChat throws on an error chunk", async () => {
  await withServer(
    (request, response) =>
      sse(response, { error: { message: "engine failed", code: "engine_error" } }),
    async (url) => {
      const client = new JXCloudClient({ baseUrl: url });
      await assert.rejects(
        (async () => {
          for await (const _ of client.streamChat("m", [{ role: "user", content: "hi" }])) {
            // no content expected
          }
        })(),
        (error) => error instanceof JXCloudError && error.code === "engine_error",
      );
    },
  );
});

test("HTTP errors surface the OpenAI error message", async () => {
  await withServer(
    (request, response) =>
      json(response, 401, { error: { message: "invalid API key", type: "authentication_error" } }),
    async (url) => {
      await assert.rejects(new JXCloudClient({ baseUrl: url }).models(), (error) => {
        assert.ok(error instanceof JXCloudError);
        assert.equal(error.status, 401);
        assert.equal(error.message, "invalid API key");
        assert.equal(error.type, "authentication_error");
        return true;
      });
    },
  );
});

test("non-JSON errors fall back to the body", async () => {
  await withServer(
    (request, response) => {
      response.writeHead(502);
      response.end("upstream exploded");
    },
    async (url) => {
      await assert.rejects(new JXCloudClient({ baseUrl: url }).health(), (error) => {
        assert.equal(error.status, 502);
        assert.equal(error.message, "upstream exploded");
        return true;
      });
    },
  );
});

test("connection failures are wrapped", async () => {
  const client = new JXCloudClient({ baseUrl: "http://127.0.0.1:1", timeoutMs: 2000 });
  await assert.rejects(client.health(), (error) => error instanceof JXCloudError);
});

test("downloadModel posts to the model store", async () => {
  await withServer(
    async (request, response) => {
      assert.equal(request.method, "POST");
      assert.equal(request.url, "/v1/models/download");
      assert.deepEqual(await readBody(request), { model: "org/name", revision: "v1" });
      return json(response, 200, { model: "org/name", path: "/models/name", size_bytes: 10 });
    },
    async (url) => {
      const client = new JXCloudClient({ baseUrl: url });
      const result = await client.downloadModel("org/name", "v1");
      assert.equal(result.path, "/models/name");
    },
  );
});

test("sessions create, list and delete", async () => {
  await withServer(
    async (request, response) => {
      if (request.method === "POST") {
        assert.deepEqual(await readBody(request), { model: "m", engine: "transformers" });
        return json(response, 200, { id: "s1", state: "ready" });
      }
      if (request.method === "DELETE") {
        assert.equal(request.url, "/v1/sessions/s1");
        return json(response, 200, { deleted: "s1" });
      }
      return json(response, 200, { object: "list", data: [{ id: "s1" }] });
    },
    async (url) => {
      const client = new JXCloudClient({ baseUrl: url });
      assert.equal((await client.createSession("m", "transformers")).id, "s1");
      assert.deepEqual(await client.sessions(), [{ id: "s1" }]);
      assert.deepEqual(await client.deleteSession("s1"), { deleted: "s1" });
    },
  );
});
