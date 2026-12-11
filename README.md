# SwiftInfer

An educational LLM inference engine in Swift and Metal. It loads **GGUF** files directly, keeps a **KV cache**, runs a dense model and a **mixture-of-experts** model, on a readable CPU oracle and on GPU kernels that are held to it. Foundation and Metal only: **no package dependencies**.

- **Models:** SmolLM2-135M-Instruct (dense `llama`, Q8_0) and OLMoE-1B-7B-0924-Instruct (MoE `olmoe`, 64 experts top-8, Q8_0 and Q4_0/Q6_K).
- **Backends:** `--backend cpu` (the oracle, Double accumulation) and `--backend metal` (weights memory-mapped, one command buffer per token).
- **Features:** tokenizer (byte-level BPE), prefill/decode, seeded sampling, prefix reuse, `chat` with the models' own templates, KV-cache ablation, MoE routing trace, kernel and whole-model parity checks, a roofline command, and Metal validation/twin gates.

The plan, design decisions, milestone results and limitations are in [`docs/plans/initiative.md`](docs/plans/initiative.md). The capstone report (measurements, methodology, explicit limitations) is [`docs/CAPSTONE.md`](docs/CAPSTONE.md).

## Requirements

An Apple Silicon Mac with macOS 15 or later and a Swift 6.2 or newer toolchain. The **Command Line Tools are enough**; Xcode is not required. With Xcode and its Metal Toolchain, `scripts/check-shaders.sh` can also lint the shaders offline; without them it prints `SKIPPED` and exits 0.

No dependencies, and nothing outside this repository is needed to build or run. The [Inference School](vendors/inference-school/README.md) submodule is study material for the docs; the code and tests do not read it.

## Fresh clone: from nothing to text

```sh
git clone <this repository> swiftinfer
cd swiftinfer
git submodule update --init --recursive       # optional: the course the chapters cite

swift build -c release
scripts/fetch-models.sh get smollm2-135m-q8   # 138 MiB, size and SHA-256 verified

# The CPU oracle, then the same text from the GPU.
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "Once upon a time" --max-tokens 32
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "Once upon a time" --max-tokens 32 --backend metal

scripts/test.sh                               # import checks, then 481 tests in 50 suites
```

On this machine that walkthrough was run from a fresh clone: the download verified, the build took under 20 s, both backends wrote byte-identical text, `swiftinfer check` passed all 40 kernel checks, and `scripts/test.sh` passed **481 tests in 50 suites** (the tests that need the large OLMoE files skip with a visible message until those files are fetched). The same clone then served the HTTP endpoints, and the optional OpenAI SDK smoke test passed.

The optional MoE models and the other commands:

```sh
scripts/fetch-models.sh get olmoe-q8      # 6.9 GiB
scripts/fetch-models.sh get olmoe-q4      # 3.66 GiB (Q4_0 matrices, Q6_K head)
scripts/fetch-models.sh headers olmoe-q8 olmoe-q4   # only the 2 MiB headers, for the metadata/tokenizer tests

.build/release/swiftinfer inspect models/SmolLM2-135M-Instruct-Q8_0.gguf [--tensors] [--metadata]
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf "Hello, world!" [--ids] [--info]
.build/release/swiftinfer generate FILE --prompt TEXT [--max-tokens N] [--backend cpu|metal]
            [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--no-kv-cache] [--trace-moe]
.build/release/swiftinfer chat FILE [--preset smollm2|olmoe] [--max-tokens N] [--ctx N] [--backend cpu|metal]
.build/release/swiftinfer bench FILE [--tokens N] [--backend cpu|metal] [--ctx N]
            [--kv-layout headMajor|tokenMajor] [--ablation] [--ablation-sizes 64,256,1024]
.build/release/swiftinfer check [FILE] [--prompt TEXT] [--tokens N]
.build/release/swiftinfer roofline [--rows N] [--columns N] [--format q8_0|q4_0|f32]
.build/release/swiftinfer metal-info [--quick]
.build/release/swiftinfer shader-source
```

`serve` exposes the same engine over HTTP: `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/responses`, each JSON or SSE, loopback by default, optional `--api-key`, no TLS. It is a local development server, not a hardened one; `scripts/sdk-smoke/` checks it with the official OpenAI Python SDK. `generate` writes the text to standard output and a report (cache size, prefill and decode speed, why it stopped, modeled cache reads) to standard error, so the output is a pipeline. `chat` reads one user message per line from standard input, writes replies to standard output, and a per-turn report (tokens reused and prefilled) to standard error; `/exit` quits and `/reset` forgets the conversation and the cache. `--no-kv-cache` is the ablation; `--trace-moe` prints every layer's selected experts, their weights, and an expert-usage histogram.

## Measured on this machine

Release build, M2 Max, the machine not idle; see the capstone report for the method and the limitations.

| Model | Backend | Decode | Share of the modeled bandwidth ceiling |
| --- | --- | --- | --- |
| SmolLM2-135M Q8_0 | CPU | 30.3 tok/s | — |
| SmolLM2-135M Q8_0 | Metal | **330 tok/s** | 13% of 2,557 |
| OLMoE-1B-7B Q8_0 | CPU | 7.3 tok/s | — |
| OLMoE-1B-7B Q8_0 | Metal | **117.5 tok/s** | 40% of 292 |
| OLMoE-1B-7B Q4_0/Q6_K | Metal | **119.9 tok/s** | 23% of 527 |

The GEMV is the readable baseline, not a tuned kernel: an isolated large Q8_0 GEMV reaches 121 to 136 GB/s (34 to 37% of a 365 to 372 GB/s streaming probe), short of the M9 70% goal. What was measured is reported; modeled bytes are always labeled modeled.

## Tests and the reference tools

`scripts/test.sh` rather than `swift test`: without Xcode, Swift Testing needs an extra compiler flag and the script adds it only there. It also enforces the import allow-list (Foundation and Metal in `Sources/`), checks that `Package.swift` declares no dependencies, and repeats the skip count at the end.

- `scripts/test.sh --validate` runs the Metal tests under Metal's API and shader validation and scans the output. A kernel that goes out of bounds does not fail the command buffer, so the script fails when a deliberate out-of-bounds **twin** is not reported, and when a real kernel is. There are 14 twins; the gate reports 17 violations, none from a real kernel.
- `scripts/check-shaders.sh` compiles the bundled shader source offline with every warning an error (28 kernels, 723 lines) and links it; it needs Xcode's Metal Toolchain and skips visibly without it.

Weights are never committed (`models/` and `*.gguf` are git-ignored); `scripts/fetch-models.sh list` shows the pinned files, sizes and hashes. Tests that need a model file skip with a visible message until it is present.

**llama.cpp** (`brew install llama.cpp`) is a development-only oracle for golden vectors and live tokenizer checks; the build and the program never need it. The committed golden files (`Tests/SwiftInferTests/Fixtures/`) are what the tests read:

- `generation-goldens.json` (M4): prompt IDs, last-position logits, greedy continuations and llama.cpp's own noise floor, regenerated by `scripts/gen-generation-goldens.py`.
- `chat-goldens.json` (M6): the chat prompts rendered by jinja2 from each file's own `tokenizer.chat_template`, with `llama-tokenize` IDs, regenerated by `scripts/gen-chat-goldens.py` in a throwaway venv.
- `olmoe-goldens.json` (M7): OLMoE's logits, noise floor and first eight greedy tokens, regenerated by `scripts/gen-olmoe-goldens.py`.
- `tokenizer-goldens.json` and `llama-unicode-classes.json` (M3): tokenizer IDs and llama.cpp's character table, regenerated by the scripts beside them.

## Documentation

One chapter per milestone, each tracing one token through the code and the decisions behind it:

| Chapter | What it covers |
| --- | --- |
| [`00-skeleton-and-toolchain`](docs/guide/00-skeleton-and-toolchain.md) | Package layout, Metal at runtime, the import allow-list, `metal-info` |
| [`01-gguf-reader`](docs/guide/01-gguf-reader.md) | GGUF parsing, validation, corruption, `inspect` |
| [`02-tensor-formats`](docs/guide/02-tensor-formats.md) | Block formats, CPU dequantization, the quantization bounds |
| [`03-tokenizer`](docs/guide/03-tokenizer.md) | Byte-level BPE, pre-tokenizers, special tokens, streaming decode |
| [`04-dense-model-on-cpu`](docs/guide/04-dense-model-on-cpu.md) | The CPU oracle: layers, KV cache, sampling, `generate` |
| [`05-metal-dense-backend`](docs/guide/05-metal-dense-backend.md) | The GPU kernels, captures, parity, validation twins, `bench` |
| [`06-kv-cache-and-chat`](docs/guide/06-kv-cache-and-chat.md) | Prefix reuse, `chat` presets, the ablation, layout experiment |
| [`07-mixture-of-experts`](docs/guide/07-mixture-of-experts.md) | Routing, expert slabs, QK-norm, `--trace-moe`, OLMoE goldens |
| [`08-mixture-of-experts-on-metal`](docs/guide/08-mixture-of-experts-on-metal.md) | Router/expert/combine kernels, capture parity, throughput |
| [`09-quantization-and-roofline`](docs/guide/09-quantization-and-roofline.md) | Q4_0/Q6_K, the GEMV roofline, predictions and the missed target |
| [`10-http-server`](docs/guide/10-http-server.md) | Sockets, HTTP/1.1, the parameter policy, Chat Completions, SSE, stop strings |
| [`11-responses-api`](docs/guide/11-responses-api.md) | The Responses object, its nine-event stream, statelessness |
| [`CAPSTONE.md`](docs/CAPSTONE.md) | The capstone report: what was built, what was measured, what is not |

## Limitations

The engine is an educational baseline, not a production runtime. The capstone report lists the limitations in full; the short list: the GEMV is below the memory roofline; the CPU is an oracle (7 to 30 tokens/s); the Metal context is limited to 4,096 positions by the attention kernel; there is no batching, continuous batching or speculative decoding, and prefill runs at decode speed; Q4_0 is not faster than Q8_0 on this kernel; the MoE on Metal reaches 40% of its ceiling; Q4_K/Q5_K, `qwen2`/`qwen3moe`, an F16 KV cache, fused kernels, `MTLBinaryArchive`, and the `xctrace` cross-check are not built; the OpenAI-compatible server is a local development server (one request at a time, no TLS, no keep-alive, no hardened parser); and no comparison with llama.cpp promises bit equality — the criteria are ranks and gaps against a measured noise floor.
