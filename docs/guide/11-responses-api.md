# 11 · The Responses API

The Responses API is the second wire shape over the same engine. A request is a string or a list of input items; a response is a **Response object** with fifteen required fields, every one written, including the nulls. The stream is nine events with contiguous `sequence_number`s, not `data: [DONE]`. This server implements the stateless form: there is no previous-response store, so `previous_response_id` is a 400 (decision D-12).

**No course lesson.** Plan section 4.5 (W5 to W7), Appendix C.2, and the OpenAI OpenAPI spec 2.3.0 are the references.

## Request and response

```sh
curl -s http://127.0.0.1:8080/v1/responses -H 'Content-Type: application/json' -d '{
  "model": "smollm2-135m-instruct-q8_0",
  "instructions": "Answer in one short sentence.",
  "input": "Name a primary color.",
  "max_output_tokens": 8, "temperature": 0
}'
```

The object has `id`, `object: "response"`, `created_at`, `status`, `completed_at`, `error`, `incomplete_details`, `instructions`, `max_output_tokens`, `model`, `output`, `parallel_tool_calls`, `previous_response_id`, `temperature`, `top_p`, `tool_choice`, `tools`, `metadata`, `usage` and the nullable `access_programs`. The output is one message with one `output_text` part, which itself has `type`, `text`, `annotations` and `logprobs`. Usage has `input_tokens`, `input_tokens_details` (`cached_tokens`, `cache_write_tokens`), `output_tokens`, `output_tokens_details` (`reasoning_tokens`) and `total_tokens`. The nulls are written with `NSNull`, not omitted.

On the token limit the status is `incomplete` and `incomplete_details` is `{"reason": "max_output_tokens"}`; on EOS or a stop string it is `completed`. An engine failure before the stream becomes the usual error envelope; after the stream has started it is an `error` event followed by `response.failed`.

## Input

- `input` as a **string**: one user message, prepended by `instructions` as a system message when present.
- `input` as a **list of items**: each `{role, content}`; roles user, assistant, system and developer (developer becomes system); content a string or a list of `input_text` parts. Images, audio and files are refused by name.
- `seed` and `top_k` are accepted as documented non-standard extensions; `store`, `metadata`, `parallel_tool_calls` and `service_tier` are accepted with no effect.
- `previous_response_id`, `conversation`, `background`, `reasoning`, `include`, `prompt`, `max_tool_calls`, `context_management`, tools, and `text.format` other than text are refused with a 400 naming the field.

## The stream

Nine events, each written as `event: <type>` and `data: {json}`:

```text
response.created                    sequence 0, the response with status in_progress, output [], usage null
response.in_progress                 sequence 1
response.output_item.added           sequence 2, the message item, status in_progress
response.content_part.added          sequence 3, the empty output_text part
response.output_text.delta           one per text piece, with delta and logprobs []
response.output_text.done            the whole text
response.content_part.done           the part with the whole text
response.output_item.done            the message with the part
response.completed (or .incomplete)   the final Response object; the last sequence number is 7 plus the number of deltas
```

`sequence_number` starts at 0 and is contiguous (with two deltas the last event is sequence 9, as in Appendix C.2). The test walks every event, checks that `type` equals the SSE event name, that the sequence is the index, and that the concatenated deltas equal the `output_text.done` text equal to the non-streamed output. The official Python SDK's `responses.create` passes both streamed and not, which checks the field names and the event union from the client's side.

## Errors

Every error is the W8 envelope, with `param` and `code` written explicitly even when null. Before streaming the HTTP status carries the class (400, 401, 404, 405, 500, 503). After streaming the status is already 200, so the failure becomes an `error` event and then a `response.failed` event whose response has `status: "failed"` and an `error` object.

## How the tests prove it

- **Required fields:** the non-streamed test lists the fifteen keys and checks the explicit nulls, the output part's four fields and the usage details.
- **Stream:** event order, contiguous sequence numbers, and deltas = done text = non-streamed text.
- **Stateless:** `previous_response_id` is a 400 naming the parameter.
- **The SDK:** `scripts/sdk-smoke/smoke.py` calls `responses.create` both ways and requires the stream's deltas to equal the plain text and the last event to be `response.completed` or `response.incomplete`.

The error and `response.failed` path is implemented but not forced by a test: making the engine fail after the first event needs a deliberately broken backend, which the engine's own tests cover separately. That is recorded as an M12 deviation.

## Not covered

- Stateful Responses (`previous_response_id`, `GET /v1/responses/{id}`) and the bounded 128-response store are the optional stretch and are **not** built (D-12).
- Tool calling, structured outputs, reasoning, background mode, and image/audio/file input are outside the scope of section 2 and are refused with a 400.
- `event:` framing is what our tests and the Python SDK expect; the plan marks the absence of `[DONE]` as `[assumed]` and this server follows the SDK.

## Read the code in this order

1. `Responses.swift`: the object builder and the nine events.
2. `APIParams.swift`: the Responses parameter policy and input conversion.
3. `ServerTests.swift`, the two Responses tests: what is promised.
