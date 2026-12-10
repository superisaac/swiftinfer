# SwiftInfer

An educational LLM inference engine in Swift and Metal. It loads GGUF files, keeps a KV cache and supports Mixture-of-Experts layers. The code is meant to be read: plain loops for the CPU reference, small Metal kernels next to it, and **no third-party dependencies** (Foundation and Metal only).

The plan, the milestone list and the progress tracker are in [`docs/plans/initiative.md`](docs/plans/initiative.md). One short chapter per milestone is in [`docs/guide/`](docs/guide/). The design follows the [Inference School](vendors/inference-school/README.md) course, included as a submodule.

## Requirements

An Apple Silicon Mac with macOS 15 or later and a Swift 6.2 or newer toolchain. The Command Line Tools are enough; Xcode is not needed.

## Build, run, test

```sh
swift build -c release                     # release builds, whenever you care about speed
.build/release/swiftinfer help
.build/release/swiftinfer metal-info       # GPU limits, runtime shader compile, bandwidth, dispatch cost
scripts/fetch-models.sh get smollm2-135m-q8                              # 138 MiB, size and SHA-256 verified
.build/release/swiftinfer inspect models/SmolLM2-135M-Instruct-Q8_0.gguf # what a GGUF file says about itself
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf "Hello, world!"  # token IDs, one per line
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32  # the CPU model, about 30 tokens per second
scripts/test.sh                            # import allow-list check, then the unit tests
```

`generate` writes the text to standard output and a report (cache size, prefill and decode speed, why it stopped) to standard error. `--temp`, `--top-k`, `--top-p` and `--seed` switch from greedy decoding to seeded sampling; `swiftinfer help` lists the rest. Only the CPU backend exists so far: it is the readable reference that the Metal backend will be measured against.

`scripts/test.sh` rather than `swift test`: without Xcode, Swift Testing needs an extra compiler flag, and the script adds it. It also checks that the sources import only Foundation and Metal and that `Package.swift` declares no dependencies.

Model weights are never committed (`models/` and `*.gguf` are git-ignored). `scripts/fetch-models.sh list` shows the pinned files. Tests that need a model file are skipped, with a visible message, until it has been fetched; `scripts/fetch-models.sh headers olmoe-q8 olmoe-q4` fetches only the 2 MiB headers of the two large OLMoE files, which is all the M1 tests, the OLMoE checks of M2 (the first rows of their embedding matrix lie inside those 2 MiB) and the OLMoE checks of M3 (a tokenizer lives in the metadata) need. The SmolLM2 checks of M2 need the complete file, and so do the M4 checks that run the model.

Some tokenizer tests compare this code with `llama-tokenize`, the reference implementation's tool (`brew install llama.cpp`). It is a development tool only, nothing in the build or the program needs it, and those tests are skipped with a visible message when it is not installed.

The tests that compare the model with llama.cpp read a small committed file (`Tests/SwiftInferTests/Fixtures/generation-goldens.json`), so they need neither llama.cpp nor Python. `scripts/gen-generation-goldens.py` regenerates that file with `llama-tokenize`, `llama-debug` and `llama-server` from the same package, for example after a llama.cpp release.
