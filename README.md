# SwiftInfer

An educational LLM inference engine in Swift and Metal. It loads GGUF files, keeps a KV cache and supports Mixture-of-Experts layers. The code is meant to be read: plain loops for the CPU reference, small Metal kernels next to it, and **no third-party dependencies** (Foundation and Metal only).

The plan, the milestone list and the progress tracker are in [`docs/plans/initiative.md`](docs/plans/initiative.md). One short chapter per milestone is in [`docs/guide/`](docs/guide/). The design follows the [Inference School](vendors/inference-school/README.md) course, included as a submodule.

## Requirements

An Apple Silicon Mac with macOS 15 or later and a Swift 6.2 or newer toolchain. The Command Line Tools are enough; Xcode is not needed. With Xcode and its Metal Toolchain, `scripts/check-shaders.sh` can also lint the shaders offline; without them it says it skipped.

## Build, run, test

```sh
swift build -c release                     # release builds, whenever you care about speed
.build/release/swiftinfer help
.build/release/swiftinfer metal-info       # GPU limits, runtime shader compile, bandwidth, dispatch cost
scripts/fetch-models.sh get smollm2-135m-q8                              # 138 MiB, size and SHA-256 verified
.build/release/swiftinfer inspect models/SmolLM2-135M-Instruct-Q8_0.gguf # what a GGUF file says about itself
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf "Hello, world!"  # token IDs, one per line
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32  # the CPU model, about 30 tokens per second
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32 --backend metal  # the same text from the GPU, roughly 250 to 290 tokens per second
.build/release/swiftinfer check            # every Metal kernel against its CPU function, on random data (no model file needed)
.build/release/swiftinfer check models/SmolLM2-135M-Instruct-Q8_0.gguf   # and the real model on both backends, capture by capture
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf --prompt "The capital of France is" --max-tokens 8  # the MoE model (6.9 GiB): about 7 tokens/s on the CPU
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf --prompt "The capital of France is" --max-tokens 8 --backend metal  # ~117 tokens/s, the same text
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q4_0.gguf --prompt "The capital of France is" --max-tokens 8 --backend metal  # the 3.66 GiB Q4_0/Q6_K file, ~120 tokens/s
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf --prompt "The capital of France is" --max-tokens 2 --trace-moe  # every layer's 8 of 64 experts, and a histogram
.build/release/swiftinfer chat models/SmolLM2-135M-Instruct-Q8_0.gguf    # a conversation: replies on stdout, per-turn reuse report on stderr
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf   # prefill and decode speed next to the modeled memory ceiling
.build/release/swiftinfer roofline --format q8_0 --rows 49152 --columns 576  # one large GEMV against the streaming-read probe
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf --ablation   # one cached step against one full recompute, at T = 64, 256, 1024
scripts/test.sh                            # import allow-list check, then the unit tests
scripts/test.sh --validate                 # the Metal tests again under Metal's validation layers, then the gate that scans their output
scripts/check-shaders.sh                   # offline lint of the shaders (needs Xcode's Metal Toolchain; says so when it skips)
```

Two architectures are supported: the dense `llama` (SmolLM2) and the mixture-of-experts `olmoe` (OLMoE-1B-7B, 64 experts of which each token uses 8), both on the CPU oracle and on Metal. The MoE model is the cut line: on Metal, `bench` measures about 84 tokens/s, 29% of its 287 tokens/s memory ceiling, with routing ids exactly the CPU's. `--trace-moe` prints every layer's selected experts and weights and an expert-usage histogram. `generate` writes the text to standard output and a report (cache size, prefill and decode speed, why it stopped) to standard error. `--temp`, `--top-k`, `--top-p` and `--seed` switch from greedy decoding to seeded sampling; `--no-kv-cache` recomputes the whole prefix at every step, which is the ablation; `swiftinfer help` lists the rest. `chat` renders each model's own conversation template, keeps the conversation between turns, and uses the KV cache of the previous turn: the second turn's report shows how many prompt tokens it reused. There are two backends. `--backend cpu`, the default, is the readable reference. `--backend metal` runs the same model on the GPU: the weights stay in the memory-mapped file, a whole token is one command buffer, and the tests require the same text as the CPU backend. It is a baseline: `bench` measures about a tenth of what the memory bandwidth would allow, and says so in its report.

`scripts/test.sh` rather than `swift test`: without Xcode, Swift Testing needs an extra compiler flag, and the script adds it. It also checks that the sources import only Foundation and Metal and that `Package.swift` declares no dependencies. With `--validate` it runs the Metal tests with Metal's API and shader validation turned on. Validation reports an out-of-bounds access only as a line of output, and the tests still pass, so the script scans the output, and it also fails when a deliberately broken kernel is *not* reported.

Model weights are never committed (`models/` and `*.gguf` are git-ignored). `scripts/fetch-models.sh list` shows the pinned files. `scripts/fetch-models.sh get olmoe-q8` fetches the 6.9 GiB MoE model and `get olmoe-q4` the 3.66 GiB Q4_0/Q6_K one (both resume after a dropped stream); the M7 tests that run it skip with a visible message without it. Tests that need a model file are skipped, with a visible message, until it has been fetched; `scripts/fetch-models.sh headers olmoe-q8 olmoe-q4` fetches only the 2 MiB headers of the two large OLMoE files, which is all the M1 tests, the OLMoE checks of M2 (the first rows of their embedding matrix lie inside those 2 MiB) and the OLMoE checks of M3 (a tokenizer lives in the metadata) need. The SmolLM2 checks of M2 need the complete file, and so do the M4 checks that run the model.

Some tokenizer tests compare this code with `llama-tokenize`, the reference implementation's tool (`brew install llama.cpp`). It is a development tool only, nothing in the build or the program needs it, and those tests are skipped with a visible message when it is not installed.

The tests that compare the model with llama.cpp read a small committed file (`Tests/SwiftInferTests/Fixtures/generation-goldens.json`), so they need neither llama.cpp nor Python. `scripts/gen-generation-goldens.py` regenerates that file with `llama-tokenize`, `llama-debug` and `llama-server` from the same package, for example after a llama.cpp release. The chat prompts are pinned the same way (`Fixtures/chat-goldens.json`): they were rendered by jinja2 from each file's own `tokenizer.chat_template` and tokenized by `llama-tokenize`; `scripts/gen-chat-goldens.py` regenerates them in a throwaway venv with `jinja2` installed, and the tests need neither.
