# 10 · The HTTP server and Chat Completions

The engine knows nothing about HTTP. `Server/` is a thin layer over `GenerationSession` and the chat presets: it parses the wire, validates the parameters, renders messages into the model's own prompt, takes the engine lock for one generation, and writes either one JSON object or a stream of server-sent events. This chapter covers the transport, the router and Chat Completions; chapter 11 covers the Responses API.

**No course lesson:** the course has no networking. The references are plan section 4.5 (the OpenAI wire ledger W1 to W10), section 7.11 (the server design), RFC 9110/9112, the OpenAI spec 2.3.0 and openai-python's stream decoder.

## What exists

| Path | What it is |
| --- | --- |
| `Server/Socket.swift` | BSD sockets: listen, accept, read, write-all, timeouts, `SO_NOSIGPIPE`, `TCP_NODELAY`. |
| `Server/HTTPRequest.swift` | An incremental parser: 16 KiB headers, explicit `Content-Length`, request-smuggling guards, byte-at-a-time tests. |
| `Server/HTTPResponse.swift` | JSON with `Content-Length`, chunked SSE, `Connection: close`, a buffered responder for tests. |
| `Server/SSEWriter.swift` | The two stream dialects: `data: {json}` plus `[DONE]` for Chat, `event:` plus `data:` for Responses. |
| `Server/APIError.swift` | The W8 envelope with explicit nulls; status classes 400/401/404/405/500/503. |
| `Server/APIParams.swift` | The parameter policy (D14), JSON helpers, message conversion. |
| `Server/EngineHost.swift` | The one shared mutable engine, behind a lock; one request at a time. |
| `Server/StopMatcher.swift` | Stop strings that may be split across tokens, without ever sending the stop. |
| `Server/ChatCompletions.swift` | `POST /v1/chat/completions`, JSON and SSE. |
| `Server/Server.swift` | Router, models, API key, logging, accept loop, one thread per connection. |
| `scripts/sdk-smoke/` | The optional official-SDK smoke test. |

## Transport decisions (D10 to D13)

- **Loopback by default.** `--host 0.0.0.0` is explicit. There is no TLS: put a reverse proxy in front if the port is exposed.
- **One request per connection**, `Connection: close`. Streaming responses are chunked, and each SSE event is one chunk in one `write`.
- **Limits:** 16 KiB of headers, `--max-body` (4 MiB by default), 15 s read and 30 s write timeouts. A conflicting or duplicate `Content-Length`, or `Content-Length` with `Transfer-Encoding`, is a 400; request `Transfer-Encoding` is a 501; a body method without a length is a 411. `Expect: 100-continue` is answered before the body is read.
- **No SIGPIPE.** `SO_NOSIGPIPE` turns a vanished client into an `EPIPE` error. A failed write while streaming cancels the generation and the handler ends the stream; the process does not crash.
- **One engine.** `EngineHost` owns the backend, the tokenizer, the preset and the KV cache. A connection thread validates, renders and tokenizes without the lock; only `generate` takes it. More than 64 connections get a 503 `server_busy`.
- **No request or response bodies in the log** unless `--log-bodies`; one line per request with method, path, status and milliseconds.

The probe the plan asked for was in the event: **Foundation on macOS does not expose the socket calls**, so `Server/` imports `Darwin` (a system module, not a dependency). `scripts/check-imports.sh` allows it **only there** and still rejects any other import outside Foundation and Metal. `TCP_NODELAY` is set on every connection; without it small SSE writes can wait on Nagle `[local]`.

## Try it

```sh
swift build -c release
.build/release/swiftinfer serve models/SmolLM2-135M-Instruct-Q8_0.gguf --port 8080 --backend metal
```

```sh
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "smollm2-135m-instruct-q8_0",
  "messages": [{"role": "user", "content": "Name a primary color."}],
  "max_completion_tokens": 4, "temperature": 0
}'
curl -sN http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "smollm2-135m-instruct-q8_0",
  "messages": [{"role": "user", "content": "Name a primary color."}],
  "max_completion_tokens": 4, "temperature": 0, "stream": true,
  "stream_options": {"include_usage": true}
}'
```

On this machine the non-streamed answer was `"The primary color is"` with `finish_reason: "length"` and a usage of 35 prompt and 4 completion tokens. The streamed answer sent the role chunk, four content chunks, a finish chunk, the usage chunk with `choices: []`, and `data: [DONE]`; the concatenated content equalled the non-streamed text. The server was run on both backends.

## From request to engine

1. **Parameter policy.** Honored: `model` (served as the real id), `messages`, `stream`, `stream_options.include_usage`, `max_completion_tokens`/`max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `n = 1`, plus the non-standard `top_k`. Accepted with no effect: `user`, `store`, `metadata`, `service_tier`, `parallel_tool_calls`, `prompt_cache_key`, `safety_identifier`. Rejected with a 400 naming the field: tools, functions, `response_format` other than text, logprobs, logit bias, penalties, images and audio, a wrong role, and so on. Unknown fields are ignored, so a new SDK parameter does not break the server.
2. **Messages.** `developer` becomes `system`; content is a string or a list of `{type: "text"}` parts; anything non-text is refused by name.
3. **Render and tokenize** with the model's preset (`smollm2` or `olmoe`, inferred from the architecture and overridable with `--preset`).
4. **Clamp** the generation limit to the remaining context; a prompt that does not fit is a 400 `context_length_exceeded`.
5. **Generate** under the engine lock. Prefix reuse means a second turn of the same conversation reuses the first turn's KV entries; the usage reports `cached_tokens`, so the client can see it.
6. **StopMatcher** holds back a tail that could become a stop string, emits the rest, and on a match emits the text before it and cancels the generation. The stop itself never reaches the client.

## Stream shape and invariants

The first chunk has `delta: {role: "assistant", content: ""}`; then one chunk per text piece; the last has an empty `delta` and the `finish_reason`; the usage chunk exists only with `stream_options.include_usage` and has `choices: []`; the stream ends with `data: [DONE]`. Every chunk carries the same `id`, `created` and `model`. A failure after the stream has started is sent as `data: {"error": {...}}`, then the stream ends.

The tests check the invariant that matters: **concatenated deltas equal the non-streamed text**, and a second turn reports `cached_tokens > 0`.

## How the tests prove it

- **`HTTPParserTests` (4):** a request fed whole and one byte at a time parses identically; conflicting/duplicate lengths, `Transfer-Encoding`, a missing length, negative length, HTTP/2, an oversized body and oversized headers are the right typed errors; `Expect: 100-continue` is visible; the stop matcher handles a split stop and releases a held tail at the end.
- **`ServerTests` (10, SmolLM2):** models list, 404/405; API key; Chat non-streamed required fields with explicit nulls and usage; streamed deltas equal the non-streamed text with the usage chunk and `[DONE]`; second-turn `cached_tokens > 0`; an unsupported parameter is a 400 naming it; Responses non-streamed and streamed (chapter 11); a client that vanishes after one event cancels without crashing.
- **`scripts/sdk-smoke/smoke.py` (optional):** the official `openai` Python SDK passed `models.list`, `chat.completions` streamed and not, the second-turn cached count and the rejected `tools`, and `responses` streamed and not, against this server on the Metal backend.

## Limitations and threats

- **Not hardened.** No TLS, no rate limits, no accounts, one request at a time, no keep-alive, no request pipelining. The HTTP parser is small and tested, but this is a local development server; R15 lists what a hardened one would still need.
- **A slow reader holds the engine lock** until its 30 s write timeout; then the write fails, the generation is cancelled and the connection closes. One request at a time is the price of one KV cache.
- **Prompt and completion bodies are not logged** unless asked; the log line has method, path, status and milliseconds (not token counts).
- **The server is extension work after the M8 cut line.** The engine did not change for it: `EngineHost` is the same session the CLI uses.

## Read the code in this order

1. `Socket.swift`, then `HTTPRequest.swift`: the transport and its guards.
2. `Server.swift`: auth, routes, accept loop, logging.
3. `EngineHost.swift`: the lock and the one engine.
4. `ChatCompletions.swift` and `StopMatcher.swift`: the stream and the stop invariant.
5. `ServerTests.swift`: what is promised.
