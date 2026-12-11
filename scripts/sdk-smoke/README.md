# SDK smoke test (optional, dev-only)

This checks the server against the **official OpenAI Python SDK**, which is the most demanding client available here. It is
not a build or test dependency: `scripts/test.sh` never runs it, and D-13 keeps it out of the product.

```sh
python3 -m venv /tmp/sdk && /tmp/sdk/bin/pip install openai
swift build -c release
.build/release/swiftinfer serve models/SmolLM2-135M-Instruct-Q8_0.gguf --port 8080 --backend metal &
/tmp/sdk/bin/python scripts/sdk-smoke/smoke.py --base-url http://127.0.0.1:8080/v1
```

It exercises `models.list`, `chat.completions` (streamed and not, a second turn's `cached_tokens`, and one rejected
parameter) and `responses` (streamed and not). The streamed text must equal the non-streamed text; the last Responses event
must be `response.completed` or `response.incomplete`. The script never compares text with llama.cpp: layer 10c compares
**shapes** with `llama-server`, not generated words.
