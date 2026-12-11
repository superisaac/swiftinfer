#!/usr/bin/env python3
"""Optional, dev-only smoke test with the official OpenAI Python SDK (plan layer 10c, D-13).

    python3 -m venv /tmp/sdk && /tmp/sdk/bin/pip install openai
    .build/release/swiftinfer serve models/SmolLM2-135M-Instruct-Q8_0.gguf --port 8080 --backend metal &
    /tmp/sdk/bin/python scripts/sdk-smoke/smoke.py --base-url http://127.0.0.1:8080/v1

The SDK is not a build or test dependency: this script is run by hand against a server, and nothing in the Swift tests imports
it. It checks models.list, chat.completions (streamed and not, a second turn's cached tokens, and one rejected parameter), and
responses (streamed and not). It never compares text with another engine, only the shapes and the stream invariants.
"""

from __future__ import annotations

import argparse
import sys

from openai import BadRequestError, OpenAI


def check(condition: bool, message: str) -> None:
    if not condition:
        sys.exit(f"FAIL: {message}")


def chat(client: OpenAI, model: str) -> None:
    messages = [{"role": "user", "content": "Name a primary color."}]
    plain = client.chat.completions.create(model=model, messages=messages, max_completion_tokens=8, temperature=0)
    text = plain.choices[0].message.content or ""
    check(bool(text), "chat.completions returned no text")
    check(plain.choices[0].finish_reason in ("stop", "length"), "bad finish_reason")
    check(plain.usage is not None, "no usage")

    streamed = ""
    finish = None
    for chunk in client.chat.completions.create(
        model=model, messages=messages, max_completion_tokens=8, temperature=0, stream=True
    ):
        if chunk.choices:
            delta = chunk.choices[0].delta
            streamed += delta.content or ""
            finish = chunk.choices[0].finish_reason or finish
    check(streamed == text, f"streamed text {streamed!r} != plain {text!r}")
    check(finish in ("stop", "length"), "stream had no finish_reason")

    second = client.chat.completions.create(
        model=model,
        messages=messages + [{"role": "assistant", "content": text}, {"role": "user", "content": "And another?"}],
        max_completion_tokens=4,
        temperature=0,
    )
    cached = second.usage.prompt_tokens_details.cached_tokens if second.usage and second.usage.prompt_tokens_details else 0
    check(cached > 0, f"the second turn reported cached_tokens={cached}")

    try:
        client.chat.completions.create(model=model, messages=messages, tools=[], max_completion_tokens=1)
    except BadRequestError as error:
        check("tools" in str(error), "the unsupported-parameter error does not name tools")
    else:
        sys.exit("FAIL: a request with tools was accepted")


def responses(client: OpenAI, model: str) -> None:
    plain = client.responses.create(model=model, input="Name a primary color.", max_output_tokens=8, temperature=0)
    text = plain.output_text or ""
    check(bool(text), "responses returned no text")
    check(plain.status in ("completed", "incomplete"), f"bad status {plain.status}")

    streamed = ""
    last = None
    for event in client.responses.create(
        model=model, input="Name a primary color.", max_output_tokens=8, temperature=0, stream=True
    ):
        last = event.type
        if event.type == "response.output_text.delta":
            streamed += event.delta
    check(streamed == text, f"streamed text {streamed!r} != plain {text!r}")
    check(last in ("response.completed", "response.incomplete"), f"last event {last}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", default="none")
    parser.add_argument("--model", default=None, help="default: the server's single model")
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    models = client.models.list()
    check(len(models.data) == 1, "models.list did not return exactly one model")
    model = args.model or models.data[0].id
    check(models.data[0].id == model, "the model id changed between calls")
    chat(client, model)
    responses(client, model)
    print(f"sdk-smoke: ok ({model})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
