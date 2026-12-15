# SwiftInfer Initiative Plan

**An educational LLM inference engine in Swift and Metal: GGUF loading, KV cache, and Mixture-of-Experts.**

| | |
| --- | --- |
| Status | **M0 to M14 implemented** (started 2026-12-09, one commit per milestone; the [progress tracker](#progress-tracker) is the source of truth). |
| Date | 2026-12-09 |
| Reference course | [`vendors/inference-school`](../../vendors/inference-school/README.md), Apache-2.0, submodule revision `c878357a8ca863b45c0b2f817d74656b6bedce29` |
| Target machine | Apple M2 Max, 32 GB, macOS 26.6.2. Toolchains: **Xcode 27.2 (Swift 6.4.2) with the Metal Toolchain**, installed during M2 and now the development default, and the **Command Line Tools (Swift 6.4)**, still installed and still supported as the minimum. See [section 4.1a](#41a-toolchain-update-xcode-and-the-metal-toolchain-local). |

**Evidence tags.** Claims in this document carry one of these tags so you can tell what was checked and what was not.

| Tag | Meaning |
| --- | --- |
| `[local]` | Measured or run on this Mac on 2026-12-09 with a throwaway probe outside the repo. |
| `[source]` | Read from an upstream spec or source on 2026-12-09: ggml `docs/gguf.md`, llama.cpp `master`, the OpenAI OpenAPI spec, openai-python, IETF RFCs, the models' `tokenizer_config.json`. |
| `[header]` | Read from the real GGUF header of a pinned model file (see [Appendix A](#appendix-a-pinned-artifacts-and-known-answer-values)). |
| `[assumed]` | Not verified. The milestone named next to it must verify it before relying on it. |

## Progress tracker

- [x] **M0** Skeleton and toolchain
- [x] **M1** GGUF reader and `inspect`
- [x] **M2** Tensor formats and CPU dequantization
- [x] **M3** Tokenizer
- [x] **M4** Dense model on CPU: KV cache, sampling, `generate`
- [x] **M5** Metal dense backend
- [x] **M6** KV-cache hardening, ablation, and `chat`
- [x] **M7** MoE on CPU
- [x] **M8** MoE on Metal  ← **cut line: the original request is fully met here**
- [x] **M9** Performance and quantization breadth
- [x] **M10** Docs and capstone report
- [x] **M11** HTTP server and Chat Completions · *extension, revision 2*
- [x] **M12** Responses API · *extension, revision 2*
- [x] **M13** Continuous batching · *extension, revision 15*
- [x] **M14** Interactive streaming REPL (`repl`) · *extension, revision 16*

---

## 1. Goal

Build a complete, runnable LLM inference engine in **Swift and Metal**, guided by the Inference School course, that:

1. loads a **GGUF** file directly, with no conversion step;
2. performs **basic autoregressive inference**: prompt text, tokens, prefill, decode loop, text;
3. keeps a **KV cache**, so each new token reads cached keys and values instead of recomputing the whole prefix;
4. supports **Mixture-of-Experts (MoE)** feed-forward layers;
5. stays **small, readable and educational**, with **zero third-party dependencies** (Foundation and Metal only).

Every capability is built twice: a readable Swift **CPU reference** (the oracle) and a **Metal** kernel. The two must agree before a milestone closes. This is the course's own method: CPU oracle first, then Metal; predict, measure, explain.

### Initiative-level acceptance (v1 is done at M8)

1. `swiftinfer generate` runs **SmolLM2-135M Q8_0** (dense) and **OLMoE-1B-7B Q8_0** (MoE) end to end on Metal from a fresh clone and produces coherent text.
2. The KV cache is on by default. Cached logits equal full-recompute logits within tolerance, the cache budget is printed, and an ablation flag shows the cost without it.
3. MoE routing is observable (`--trace-moe`) and matches the CPU oracle exactly on selected experts.
4. `Package.swift` declares **no dependencies**, and a script enforces that `Sources/` imports only `Foundation` and `Metal`.
5. Every kernel has a CPU oracle and a parity test. Every convention in [section 4.3](#43-convention-ledger-where-gguf-differs-from-the-course) has a named test.

**Extension (revisions 2 and 15, after the cut line).** An OpenAI-compatible HTTP server, `swiftinfer serve`, exposing `POST /v1/chat/completions` (M11) and `POST /v1/responses` (M12), and continuous batching across KV cache slots (M13): requests that arrive together share one forward pass, prefill chunks interleave with decode tokens, and `bench --batch` measures the speedup and checks that every sequence keeps its solo tokens. None of this changes the five acceptance items or the M8 cut line. Its own exit criteria are in section 9.

## 2. Scope

| | Supported |
| --- | --- |
| **v1 (M0 to M8)** | Apple Silicon, macOS 15+. GGUF v3 little-endian. Architectures `llama` (dense, GQA, tied or untied LM head) and `olmoe` (MoE). Tensor types F32, F16, BF16, **Q8_0**. GPT-2-style byte-level BPE tokenizer with the pre-tokenizers `olmo` and `smollm` (any other `tokenizer.ggml.pre` name, `gpt-2` included, is refused with a typed error). Batch size 1. Greedy, temperature, top-k, top-p sampling with a seed. F32 KV cache. CPU oracle and Metal backends. CLI. |
| **Later (M9, optional)** | **Q4_0 and Q6_K** (needed to run the 3.7 GiB OLMoE file, see C10), simdgroup-optimized kernels with a roofline report, F16 KV cache, batched prefill. Stretch: Q4_K/Q5_K, `qwen2` and `qwen3moe` architectures, SentencePiece tokenizer. |
| **Server (M11, M12, M13)** | One loaded model, text only: `GET /v1/models`, `POST /v1/chat/completions` and `POST /v1/responses`, each with JSON and SSE streaming. Loopback by default, optional bearer key. M13 adds continuous batching: `--slots` independent KV cache slots (default 4 on Metal, 1 on the CPU), one scheduler step per forward pass, decode tokens before prefill chunks under `--batch-tokens`, and a FIFO queue for requests beyond the slots. Optional stretch: stateful Responses (`previous_response_id`). |
| **REPL (M14)** | `swiftinfer repl FILE`: an interactive, ollama-like conversation on standard input and output. Replies stream token by token as the session produces them. Slash commands `/help`, `/show`, `/set KEY VALUE`, `/clear`, `/bye` (aliases `/exit`, `/quit`, `/reset`); multiline messages between `"""` lines; `--system TEXT`; prompts and statistics on standard error only on a terminal. No readline history or Ctrl-C cancellation. |
| **Not planned** | Training or fine-tuning. Speculative decoding (course prototype P046 stays course-only). Paged, ring or quantized KV caches (P026 to P028), so each slot reserves its full `--ctx` capacity. Token-grouped (sorted) expert prefill, so a MoE batch re-reads each token's experts. Jinja chat templates. Multimodal. Non-Apple GPUs. Big-endian GGUF. IQ and ternary quant types. Matching llama.cpp's speed or feature set. In the server: tool or function calling, structured outputs (`response_format`), logprobs, embeddings, image or audio input, `n > 1`, TLS, CORS, rate limits or accounts. Requests that use them get an explicit HTTP 400, never a silent ignore. |

---

## 3. What the course gives us, and what it does not

The course builds a complete engine in 47 lessons, but it deliberately stops short of a real model. Its capstone ([P047]) runs generation on the **CPU** and uses Metal only as a "verification slice" for fused QKV and RoPE.

| Need | Course lesson | We reuse | Gap we must close |
| --- | --- | --- | --- |
| Dot, GEMV, GEMM | [P001], [P004], [P005] | Kernel structure; CPU-oracle-first workflow | Block-quantized weight inputs; simdgroup reductions; no per-call buffers |
| RMSNorm, SwiGLU, softmax | [P008], [P009], [P010] | Formulas; direct-gamma convention | QK-norm variants |
| Embedding, tied output | [P013] | Semantics | Quantized row gather; `output.weight` may be absent |
| RoPE | [P015] | Math | NEOX pairing, partial rotary, `freq_base` from metadata |
| GQA and cached attention | [P018], [P023] | Head mapping; append-then-attend contract | Efficient per-head kernel; device-resident cache |
| KV cache | [P022] to [P025] | Budget formula `2 L T Hkv dh b`; invariants | Device buffers, context limits, prefix reuse, ablation |
| Quantization | [P029] to [P034] | Mindset: producer and consumer conventions must match; error metrics | GGUF block formats differ from the course format (C3, C4) |
| Block assembly, prefill, decode | [P035], [P039], [P040] | Pre-norm order; state machine; session | MoE branch; architecture variants |
| Weight loading | [P036] | Trust-boundary discipline; corruption matrix | GGUF itself; mmap; 3-D tensors |
| Tokenizer | [P037] | Round-trip contract; leftmost tie-break | Real vocabulary; pre-tokenizer regexes; special tokens; byte-to-unicode map |
| Sampling | [P038] | Fixed policy order; seeded draw | Almost nothing; reuse the design |
| Memory planning | [P041] | Arena idea | Static scratch buffers for Metal |
| Parity | [P042] | Named captures; first-divergence report | Captures from GPU buffers; an external reference |
| Profiling, roofline | [P006], [P044] | Prefill/decode split; bytes-per-token thinking | GPU timing; per-token byte accounting |
| **MoE** | **none** | none | **The whole topic.** `grep` finds no occurrence of "MoE" or "expert" in the course `[local]`. |
| **HTTP and OpenAI API** | **none** | none | **The whole topic.** `grep` finds no `openai`, `chat/completions`, `URLSession` or `NWListener` in the course. Its only networking remark is a future-transport idea in `docs/PLAYGROUND-APP-PLAN.md`, which is not a lesson `[local]`. |

Specific gaps that shaped the design `[local]`:

- **G1. No GGUF.** P036 states its container "is not SafeTensors, GGUF, or compatible with either". It is a JSON-header, Float32-only fixture format.
- **G2. Fixture tokenizer.** P037 ships 266 entries and eight merges, with no pre-tokenizer regex and no special-token handling.
- **G3. Course-specific quantization.** P031 uses two's-complement nibbles packed as adjacent pairs plus a separate Float32 scale array. GGUF blocks are different (C3, C4), so the course kernel `fused_q4_gemv` cannot be reused.
- **G4. One-shot Metal pipelines.** The pipeline we read in detail (`MetalGEMVPipeline.multiply`) creates its buffers per call, commits and calls `waitUntilCompleted`. The capstone itself reports per-call Metal allocation and waits and rejects them as a backend design. We need persistent pipelines, device-resident weights and one command buffer per token.
- **G5. Redundant attention kernel.** P023 assigns one thread per output feature and recomputes the full Q·K dot product in every thread. Good for teaching, wasteful for an engine.
- **G6. Tests need XCTest.** The course's tests import XCTest. It was absent when this plan was written (Command Line Tools only); Xcode, installed later, provides it (section 4.1a). Our tests stay on Swift Testing, which runs on both toolchains.

The course remains the **conceptual spine**: every milestone below names the lessons it builds on, and we keep its vocabulary (prefill, decode, residual stream, captures).

---

## 4. Verified facts

### 4.1 This machine `[local]`

These results came from throwaway probes kept **outside the repo** (a Metal feasibility program, a scratch SwiftPM package, a GGUF header dumper). M0's `metal-info` and M1's `inspect` reproduce them as supported features, so the evidence stays re-checkable. **The table below is the Command Line Tools baseline, probed before Xcode was installed. It is still the supported minimum; section 4.1a records what changed afterwards.**

| Fact | Result |
| --- | --- |
| Hardware / OS / toolchain | Apple M2 Max, 32 GB (34,359,738,368 B), macOS 26.6.2, Swift 6.4 (`swiftlang-6.4.0.34.1`), Command Line Tools only. No `Xcode.app`. |
| Offline Metal compiler | **Absent.** `xcrun --find metal` fails. The course's own setup check would fail here. |
| Runtime shader compile | **Works.** `device.makeLibrary(source:)` compiled kernels using `simd_sum`, `half`, `bfloat`, and an 18-byte `struct { half d; uchar qs[16]; }` bound at a 32-byte buffer offset. All produced correct results. |
| SwiftPM loop | **Works.** A scratch package with `resources: [.copy("Metal")]`, `Bundle.module` lookup, runtime compile and dispatch: `swift build` and `swift run` succeeded (output `[2.0, 3.0, 4.0]`). Harmless linker warnings about missing CLT search paths. |
| Unit tests | **XCTest is not installed.** Swift Testing fails by default with `plugin for module 'TestingMacros' not found`; `--build-system native` fails with `no such module 'Testing'`. It **passes** with `swift test -Xswiftc -plugin-path -Xswiftc /Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/testing`. A wrapper script is therefore mandatory (M0). |
| GPU limits | Unified memory. `maxBufferLength` 19,169 MiB. `recommendedMaxWorkingSetSize` 25,559 MiB. Threadgroup memory 32,768 B. SIMD width 32. Max 1,024 threads per threadgroup. Page size 16 KiB. |
| Zero-copy weights | A **5 GiB + 12,345 B** read-only private `mmap`, wrapped with `makeBuffer(bytesNoCopy:)` (length rounded up to a page), was accepted. A GPU read through `setBuffer(offset:)` at byte **4,831,838,240** (above 4 GiB) returned the right value. |
| Memory bandwidth | 1 GiB streaming read: **best 363 GB/s, mean 357 GB/s** (spec: 400 GB/s). M0's `metal-info` later measured a best of 349 to 358 GB/s over six runs. |
| Dispatch overhead | 1,000 dependent dispatches in one encoder: **1.1 µs GPU, 1.9 µs wall** each. M0's `metal-info` later measured 1.1 to 2.3 µs GPU and 1.3 to 2.5 µs wall over seven runs, so read this as "a couple of microseconds". |
| Not installed | ollama. When this baseline was probed, also llama.cpp and every `.gguf` file; the pinned models were fetched in M1 and M2, and llama.cpp 1.1.1 was installed at the start of M3 (decision D-2, [section 4.1b](#41b-reference-runtime-llamacpp-local)). |

Consequences: decode will be **bandwidth-bound, not launch-bound** (about 400 dispatches per token cost under 1 ms). Shaders are compiled at runtime from `.copy` resources (this baseline had no offline compiler; D3 explains why the choice stays now that there is one). Tests run through a wrapper script on the Command Line Tools. Weights can stay mmapped and be bound to the GPU without copying.

### 4.1a Toolchain update: Xcode and the Metal Toolchain `[local]`

Xcode 27.2 and the Metal Toolchain were installed on 2026-12-09, during M2, and `xcode-select` now points at Xcode. The Command Line Tools were not removed, so one machine can run both: `DEVELOPER_DIR=/Library/Developer/CommandLineTools` selects the old toolchain for a single command, and `xcode-select -p` honors it (so `scripts/test.sh` follows the override). The default is switched with `sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`. Everything below was run on this machine, with throwaway code in a scratch directory outside the repo.

| Fact | Result |
| --- | --- |
| Active toolchain | `xcode-select -p` is `/Applications/Xcode.app/Contents/Developer`: Xcode 27.2 (27B52), Apple Swift 6.4.2 (`swiftlang-6.4.2.1.9`), macOS SDK 27.2. The license and first-launch checks pass. The Command Line Tools (Swift 6.4, `swiftlang-6.4.0.34.1`, SDK 27.0) are still installed. |
| Metal Toolchain | A separate component. Before it was installed, `xcrun metal` failed and its message named the command to get it (`xcodebuild -downloadComponent MetalToolchain`). It is mounted from a cryptex at a path that contains its version and a random suffix (`/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.<suffix>/Metal.xctoolchain`), so scripts must call `xcrun metal` and never use a fixed path. `metal` is 32023.922 (`metalfe-32023.922.4`); `metallib`, `metal-ar`, `metal-objdump`, `metal-nt` and `metal-source` are beside it. |
| Offline compile of our shaders | **Works.** The M0 shaders, joined as `MetalContext` joins them (`Common.metal` first), compile with `xcrun metal -std=metal3.2 -fmetal-math-mode=safe -Wall -Wextra -Werror` and link with `metallib`. The library loads, exports the same three functions as the runtime-compiled one, and `add_one` returns identical values from both. Without `-std` the SDK 27.2 compiler defaults to Metal 4.0 (`__METAL_VERSION__` is 400), so a lint must pin the language version that `MetalContext` sets at runtime (`.version3_2`). |
| SwiftPM `.process` for `.metal` files | **Works under Xcode, fails on the Command Line Tools.** In a scratch package, `resources: [.process("Shaders")]` made `swift build` write `default.metallib` into the resource bundle (the bundle held only that file), and the library loaded. On the Command Line Tools the same package fails with `unable to spawn process 'metal'`. The failing command line shows SwiftPM's rule using `-fmetal-math-mode=fast -fmetal-math-fp32-functions=fast` and no language flag, whereas parity work needs `.safe` math (7.8). |
| Tests | `swift build --build-tests` and `swift test` need **no extra flag** under Xcode: XCTest and Swift Testing are in its platform folder. **All 86 tests pass on both toolchains**, and both build the library and the tests cleanly with warnings as errors. Xcode: Swift Testing 2403, no linker warnings. Command Line Tools: Swift Testing 2084, five linker warnings. `scripts/test.sh` needed no change. |
| Metal validation | The layers load from `/System/Library/PrivateFrameworks/MetalTools.framework`, part of macOS: `DYLD_PRINT_LIBRARIES` showed no library from Xcode.app. `MTL_DEBUG_LAYER=1` prints "Metal API Validation Enabled" and `MTL_SHADER_VALIDATION=1` prints "Metal GPU Validation Enabled". A kernel that writes 16 floats past the end of a 64-byte buffer, which stays inside the same page and is invisible otherwise, is reported as `[GPUDebug] Invalid device store at offset 64, executing kernel function: "past_the_end"`, followed by the buffer length (64), the encoder and dispatch index, and the source line and column. An in-bounds kernel produced no message. **Two traps.** The message is redacted to `<private>` in the unified log unless `OS_ACTIVITY_DT_MODE=YES` is set, which prints it to the terminal in the clear. And `commandBuffer.status` is still `completed` with no error, so the violation cannot be seen through the API: a gate has to scan the output for `[GPUDebug]`. Setting `shaderValidation = .enabled` on the pipeline descriptor, without the environment variable, produced no message in the probe. |
| Profiling | `xcrun xctrace record --template "Metal System Trace" --launch -- <command>` works from a terminal, and `xcrun xctrace export` writes any table as XML. A trace of `swiftinfer metal-info --quick` held 85 table schemas, among them `metal-gpu-intervals` (3,595 rows of GPU activity), `metal-gpu-counter-intervals`, `gpu-counter-value` and `gpu-shader-profiler-interval`. It worked although `DevToolsSecurity -status` reports "Developer mode is currently disabled". `xctrace list templates` also offers Time Profiler, CPU Counters, System Trace and Game Performance. |
| Not verified | `[assumed]` GPU frame capture to a `.gputrace` file (`MTL_CAPTURE_ENABLED`, `MTLCaptureManager`); what the counter tables contain, beyond the fact that they exist; whether a Mac with only the Command Line Tools has the validation layers (they ship in the OS, but none was tried). |

**What this changes.** Nothing the project requires: it still builds, runs and passes its tests on the Command Line Tools alone, and D15 keeps it that way. What changes is what the author can use while developing: no test-runner workaround, no linker warnings, an offline compile for linting shaders (7.8), a validation layer for out-of-bounds kernel accesses (layer 4b), and GPU timelines in the terminal (M9). D3, runtime compilation, stays.

### 4.1b Reference runtime: llama.cpp `[local]`

llama.cpp 1.1.1 (Homebrew; build 12977, commit `1579b02545274244eb159d204218d8dfab37baf0`, MIT) was installed on 2026-12-09, at the start of M3, which settles D-2. It is a development tool. Nothing in the build, the library or the CLI needs it, and the tests that call it skip with a visible message when it is absent.

| Fact | Result |
| --- | --- |
| Binaries | `/opt/homebrew/bin` holds `llama-tokenize`, `llama-cli`, `llama-completion`, `llama-eval-callback`, `llama-perplexity`, `llama-server`, `llama-gguf`, `llama-bench`, `llama-debug` and about 30 more. M3 used only `llama-tokenize`; M4 added `llama-server` and `llama-debug` (below). `llama-eval-callback` (a candidate oracle for layer 5) and `llama-cli` are present but have not been run yet; `llama-server` is also the reference for layer 10c. |
| Tokenizer invocation | `llama-tokenize -m MODEL --stdin --no-escape --ids --log-disable --no-bos [--no-parse-special]` prints a list such as `[19556]`; one call takes about 0.13 s. `--stdin` passes every byte through, a NUL byte included (SmolLM2: `a`, NUL, `b` gives `[81, 190, 82]`). |
| Source | The C++ source of that commit (`llama-vocab.cpp`, `unicode.cpp`, `src/unicode-data.cpp`) was **read as text** to get the tokenizer rules (7.3). Only the installed binaries were run. |
| Generation oracle (M4) | `scripts/gen-generation-goldens.py` drives three tools: `llama-tokenize` for the prompt IDs, `llama-debug --save-logits` for the raw logits at the last prompt position, and `llama-server` (endpoint `/completion`, the prompt given as token IDs, so that no tokenizer is involved) for a greedy continuation with the five largest log-probabilities at every step. The reference run is the CPU backend with an F32 KV cache and no flash attention (`-ngl 0 -ctk f32 -ctv f32 -fa off`), the configuration closest to this engine. The server's log-probabilities and the debug tool's logits differ by a per-position normalizer, so the tests compare **gaps** between candidates, never one number against the other. |
| **Noise floor** (M4) | llama.cpp does not agree with itself. Against the reference run, an F16 KV cache and the Metal backend move the logits at the last prompt position by up to **1.07** (largest difference over the whole vocabulary: 0.80 and 1.07 for the first prompt, 0.92 and 0.79 for the second, 0.76 and 0.58 for the third; means 0.14 to 0.37). Its CPU path also rounds the activations to Q8_0 (C11), which this engine does not do. A comparison with llama.cpp can therefore not be tighter than about one logit, and the tolerances in `GenerationGoldenTests` are set against these measurements (R3). |
| `llama-tokenize` can die with SIGBUS (M4) | It initializes ggml's Metal backend even to tokenize, and `--device none` does not prevent that (the Metal framework is loaded either way). The shader compile goes through Apple's shared on-disk compiler cache, and when two launches overlap, a reader can be killed (`MTLCompilerFSCache::getElementImpl`, "FS pagein error: 22 Invalid argument"; exit status 10, which is SIGBUS on macOS). Five crash reports exist, three from M3 and two from one overlapping pair of launches in M4. The cache is shared by every Metal application of the user and was **not** cleared to reproduce the crash. The test support now makes the first launch alone and retries a death by signal up to three times, and nothing else. |

### 4.2 Real GGUF headers `[header]`

Only the first 6 to 12 MB of each file was fetched (HTTP range request) and parsed with a throwaway script. No weights were downloaded.

| | SmolLM2-135M-Instruct Q8_0 | OLMoE-1B-7B-0924-Instruct Q8_0 | OLMoE Q4_0 |
| --- | --- | --- | --- |
| `general.architecture` | `llama` | `olmoe` | `olmoe` |
| Blocks / `n_embd` | 30 / 576 | 16 / 2048 | same |
| Heads / KV heads / head dim | 9 / 3 / 64 | 16 / 16 / 128 (MHA, no GQA) | same |
| FFN width | 1536 (dense) | 1024 **per expert** (`feed_forward_length`) | same |
| Experts / used per token | none | 64 / 8 | same |
| `rope.freq_base` / trained ctx | 100000 / 8192 | 10000 / 4096 | same |
| `rope.dimension_count` | 64 | **absent** (M4: fall back to the head dimension, 128 `[assumed]`) | same |
| RMS epsilon | 1e-5 | 1e-5 | same |
| Vocabulary | 49,152 | 50,304 | same |
| Tokenizer model / pre | `gpt2` / `smollm` | `gpt2` / `olmo` | same |
| Merges | 48,900 | 50,009 | same |
| BOS / EOS | 1 `<\|im_start\|>` / 2 `<\|im_end\|>` | 50279 `<\|endoftext\|>` for both | same |
| `add_bos_token` | false | false | same |
| LM head | **absent: tied** to `token_embd` | separate `output.weight` | separate, **Q6_K** |
| Router `ffn_gate_inp` | n/a | **F32** `[2048, 64]` | F32 |
| Tensor types | F32 61, Q8_0 211 | F32 81, Q8_0 114 | F32 81, **Q4_0 113, Q6_K 1** |
| Tensors / metadata keys | 272 / 37 | 195 / 38 | 195 / 38 |
| Data section starts at byte | 1,785,952 | 1,782,240 | 1,782,240 |
| File size (bytes) | 144,811,360 | 7,359,943,136 | 3,928,037,856 |

**Layout invariant that held exactly for all three files:** `dataStart + max(tensorOffset + tensorBytes) == fileSize`. M1 asserts it on all three files (`GGUFKnownAnswerTests`).

### 4.3 Convention ledger: where GGUF differs from the course

This is the plan's most important table. The course repeatedly warns that a convention bug looks like "quantization noise" until it is checked ([P034]). Each row becomes a **named test**.

| ID | Topic | Course | GGUF / llama.cpp | Our rule |
| --- | --- | --- | --- | --- |
| C1 | Dimension order | `[out, in]` row-major | `dims[0]` is the contiguous (input) dim. `attn_k` has dims `[576, 192]`, meaning 192 rows of 576 `[header]` | Keep dims as stored; `cols = dims[0]`, `rows = dims[1]`. Memory is identical to the course layout. |
| C2 | 3-D expert tensors | none | `ffn_gate_exps` dims `[2048, 1024, 64]`; `ffn_down_exps` `[1024, 2048, 64]` `[header]` | Expert `e` is a contiguous slab of `rows × rowBytes` at `e × slabBytes`. Use 64-bit offsets. |
| C3 | Q8_0 block | course INT8 uses a separate scale array | 34 B per 32 weights: fp16 `d`, 32 × int8. `y = qs[j]·d` `[source]` | Read blocks in place; never repack. Confirmed at M2 `[local]`: every Q8_0 block of the SmolLM2 file decodes like an independent decoder and re-quantizes to its own bytes. The round-trip bound is `d/2 + 127·|d − d16|`, not half a step (7.2). |
| C4 | **Q4_0 block** | two's-complement nibbles, **adjacent pairs**, separate Float32 scales | 18 B per 32 weights: fp16 `d`, 16 B. `y[j] = ((qs[j] & 0xF) − 8)·d` and **`y[j+16] = ((qs[j] >> 4) − 8)·d`** `[source]` | Low nibbles are elements 0 to 15, high nibbles 16 to 31. Offset-binary, not two's complement. Confirmed at M2 `[local]`: for the same OLMoE token, the Q4_0 embedding row has cosine 0.993 on average with the Q8_0 row under this layout, and 0.067 under adjacent pairs. |
| C5 | K-quant blocks (M9+) | none | Q6_K 210 B and Q4_K 144 B per 256 weights `[source]` | Transcribe from `ggml-quants.c` at M9, with byte-exact fixtures. |
| C6 | **RoPE pairing** | adjacent pairs `(2i, 2i+1)` only | `llama`: adjacent (`NORM`). `olmoe`, `qwen2`, `qwen3`, `qwen3moe`: offset by `n_rot/2` (`NEOX`) `[source]` | `RopeStyle` flag in `ArchSpec`; honor `rope.dimension_count` (partial rotary) and `rope.freq_base`. |
| C7 | **QK-norm** | none | `olmoe`: RMSNorm over the **whole** projected Q/K (`[n_embd]`) before the head reshape. `qwen3moe`: **per head** (`[head_dim]`). Both before RoPE `[source]` | `ArchSpec.qkNorm` is `.none`, `.wholeVector` or `.perHead`. |
| C8 | **Router semantics** | none | F32 `[n_embd, n_expert]`; **softmax over all experts, then top-k**; renormalize the k weights: `olmoe` no, `llama`/Mixtral yes, `qwen3moe` yes; optional `expert_weights_scale` `[source]` | `ArchSpec.moe.renormalizeTopK`; metadata overrides when present. |
| C9 | Tied LM head | explicit option | No `output.weight` means reuse `token_embd.weight` `[header]` `[source]` | Fall back automatically; report it in `inspect`. |
| C10 | **Mixed quantization in one file** | uniform | OLMoE "q4_0" holds **one Q6_K tensor** (`output.weight`) `[header]`. llama.cpp bumps the LM head to Q6_K for most quant mixes (consistent with this file; the rule itself is `[assumed]`) | Choose the kernel **per tensor**, never from `general.file_type`. Supporting Q4_0 alone does **not** load the Q4_0 OLMoE file. |
| C11 | Activation precision | F32 | llama.cpp's CPU backend **quantizes activations to Q8_0** (`vec_dot_type = Q8_0`) for Q4_0/Q8_0 dot products `[source]` | We keep F32 activations. Parity with llama.cpp is rank- and tolerance-based, **not bit-exact**. |
| C12 | RMSNorm | direct gamma | `x · rsqrt(mean(x²) + eps) · w`, eps from `attention.layer_norm_rms_epsilon` `[source]` | Same as [P010]. |
| C13 | Attention scale and GQA | `1/√dh`; `kvHead = q / (Hq/Hkv)` | Same `[source]` | Same as [P018]. |
| C14 | BOS handling and special tokens in chat | explicit policy | `add_bos_token` is false in both models; chat templates insert BOS as literal text `[header]` | Presets emit **segments**: special tokens as IDs looked up by name, message text as plain text tokenized with `parseSpecial: false`. User text such as `<\|im_end\|>` stays literal and cannot forge a turn boundary (7.3). **Refined at M3:** `parseSpecial: false` keeps *control* tokens out of user text, but user-defined tokens are still matched, as in llama.cpp (OLMoE's runs of spaces and its `\|\|\|IP_ADDRESS\|\|\|` markers `[source]` `[local]`). So a preset inserts every control token by ID, and does not rely on the flag to keep user text from becoming a user-defined token. |
| C15 | Alignment | n/a | Tensor offsets are relative to the data start; `general.alignment` defaults to 32 `[source]` | Validate every offset is a multiple of alignment. |

### 4.4 MoE ledger `[source]`

All verified in llama.cpp `src/models/*.cpp` and `build_moe_ffn` in `src/llama-graph.cpp`.

For one token `x` (the post-`ffn_norm` hidden vector):

```text
logits  = Wrouter · x                       // [n_expert], F32 router
probs   = softmax(logits)                   // over ALL experts
top     = topK(probs, n_expert_used)        // selected expert ids
w       = probs[top]
if renormalizeTopK:  w = w / sum(w)         // sum clamped away from 0
w      *= expert_weights_scale              // only if present and not 0 or 1
y_e     = Wdown[e] · ( silu(Wgate[e]·x) ⊙ (Wup[e]·x) )   for e in top
out     = Σ_k w[k] · y_{top[k]}             // then residual add
```

| Arch | Gating | Renormalize top-k | QK-norm | RoPE | Shared expert | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `olmoe` | softmax | **no** | whole vector | NEOX | none | MHA; expert width = `feed_forward_length`; **v1 target** |
| `llama` with experts (Mixtral) | softmax | yes | none | NORM | none | Same tensor names; no small model to test with |
| `qwen3moe` | softmax | yes | per head | NEOX | none | Width from `expert_feed_forward_length`; tied-head fallback; **stretch** |
| `qwen2moe` | softmax | no | none | NEOX | **yes**, sigmoid-gated (`ffn_gate_inp_shexp` `[n_embd]`) | Out of scope |

Why MoE is interesting for a bandwidth-bound decoder: only `n_expert_used / n_expert` of the expert bytes are read per token. OLMoE reads 8 of 64 experts, so a 7.4 GB file costs about **1.26 GB per token** (section 10).

### 4.5 OpenAI wire ledger (extension, M11 and M12) `[source]`

Read on 2026-12-09 from the OpenAI OpenAPI spec (version 2.3.0; snapshot hash in [Appendix C](#appendix-c-openai-wire-examples)), openai-python's `_streaming.py`, llama.cpp's server documentation, and RFC 9110 and 9112. The spec's paths carry no `/v1`: it comes from the spec's `servers` entry, `https://api.openai.com/v1`, so we mount every route under `/v1`.

| ID | Topic | What the sources say | Our rule |
| --- | --- | --- | --- |
| W1 | Chat request | Required: `model`, `messages`. `max_tokens` is deprecated in favor of `max_completion_tokens`. `stop` is a string, 1 to 4 strings, or null. `n` defaults to 1. `stream_options.include_usage` exists. | Honor these plus `temperature`, `top_p` and `seed`; everything else follows the policy table in 7.11. |
| W2 | Chat response | Required: `id`, `object` = `chat.completion`, `created`, `model`, `choices`. Each choice requires `index`, `message`, `finish_reason` and **`logprobs`** (null is allowed). A message requires `role` = `assistant` and `content` (string or null). `finish_reason` is one of `stop`, `length`, `tool_calls`, `content_filter`, `function_call`. | Write `refusal: null` and `logprobs: null` explicitly. Use only `stop` and `length`. |
| W3 | Chat stream | `object` = `chat.completion.chunk`. A chunk requires `id`, `created`, `model`, `choices`; a chunk choice requires only `index` and `delta`, and `finish_reason` is nullable. With `include_usage`, one extra chunk with **`choices: []`** and the usage comes before `data: [DONE]`, and **every other chunk carries `usage: null`**. | Same `id`, `created` and `model` on every chunk. Always send `finish_reason`, null until the last chunk. |
| W4 | SSE framing | openai-python decodes the WHATWG event stream: a blank line ends an event, several `data:` lines are joined, lines starting with `:` are ignored, `event:` is optional. It stops at `data: [DONE]`. In its legacy stream mode a payload with a top-level **`error`** raises `APIError`. | One compact JSON object per `data:` line. A failure after streaming has started is sent as `data: {"error": {...}}`. |
| W5 | Responses request | **No required field.** Fields we use: `model`, `input` (a string, or an array of items), `instructions`, `stream`, `max_output_tokens`, `temperature`, `top_p`. `store` defaults to true. There is **no `seed` and no `top_k`**. An easy message is `{role, content}` with `role` one of user, assistant, system, developer, and `content` a string or a list of `input_text` parts. | Accept `seed` and `top_k` as documented non-standard extensions. |
| W6 | Responses object | **15 required fields:** `id`, `object` = `response`, `created_at`, `error`, `incomplete_details`, `instructions`, `model`, `tools`, `output`, `parallel_tool_calls`, `metadata`, `tool_choice`, `temperature`, `top_p`, and the new nullable `access_programs`. An output message requires `id`, `type`, `role`, `content`, `status`. An `output_text` part requires `type`, `text`, `annotations` and **`logprobs`**. `usage` requires `input_tokens`, `input_tokens_details` (`cached_tokens`, `cache_write_tokens`), `output_tokens`, `output_tokens_details` (`reasoning_tokens`) and `total_tokens`. `status` is one of completed, failed, in_progress, cancelled, queued, incomplete; `incomplete_details.reason` includes `max_output_tokens`. | Write every required field, with explicit nulls. |
| W7 | Responses stream | The event union has 59 members; we need nine: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, then `response.completed` (or `response.incomplete`, `response.failed`). Every event has `type` and `sequence_number`; text events also require `item_id`, `output_index`, `content_index` and `logprobs`. | Send `event: <type>` and `data:` for each event; `sequence_number` counts from 0. No `[DONE]` `[assumed]`. |
| W8 | Errors | `{"error": {type, message, param, code}}`. All four are required; `param` and `code` are nullable. | The HTTP status carries the class; `param` names the offending field. |
| W9 | Models | `{object: "list", data: [{id, object: "model", created, owned_by}]}`. llama-server returns exactly one entry and takes the id from `--alias`. | The same: one entry; `--model-name` sets the id. |
| W10 | HTTP framing | RFC 9112: a server SHOULD answer an unknown transfer coding with 501, MAY answer a body without `Content-Length` with 411, and SHOULD prefer length-delimited or chunked bodies over close-delimited ones, because a truncated close-delimited body looks complete. RFC 9110: on `Expect: 100-continue` an origin server MUST send either a final status or `100 Continue` immediately, without waiting for the body. | Request bodies need `Content-Length` (else 411); `Transfer-Encoding` on a request is a 501. Streaming responses are chunked. Answer `100 Continue` at once. |

---

## 5. Target models

| ID | Model (GGUF) | Why | Milestones |
| --- | --- | --- | --- |
| **T0** | SmolLM2-135M-Instruct **Q8_0**, `bartowski/SmolLM2-135M-Instruct-GGUF`, 138 MiB | Tiny, dense, GQA 9/3, tied head, GPT-2 BPE (`smollm`). Fast iteration. | M1 to M6, M11, M12 |
| **T1** | OLMoE-1B-7B-0924-Instruct **Q8_0**, `allenai/OLMoE-1B-7B-0924-Instruct-GGUF`, 6.85 GiB | Real MoE (64 experts, top-8), MHA, whole-vector QK-norm, NEOX RoPE. Uses only F32 and Q8_0. | M7, M8 |
| T1b | Same repo, **Q4_0**, 3.66 GiB | About 2× faster. Needs Q4_0 **and** Q6_K (C10). | M9 |
| T2 (stretch) | Qwen2.5-0.5B-Instruct (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, Q8_0 0.63 GiB) | Second dense arch: NEOX, QKV biases `[assumed]`, tied head `[assumed]`. Tests the `ArchSpec` design. | after M9 |
| T3 (stretch) | Qwen3-30B-A3B Q4_K_M (`Qwen/Qwen3-30B-A3B-GGUF`, 17.28 GiB) | Large MoE. Needs K-quants. The repo has **no Q4_0 file**. Fits `maxBufferLength` (18.7 GiB) with 1.4 GiB to spare. | after M9 |
| Synthetic | Tiny dense and MoE GGUFs written by our own test-support writer | Hermetic tests with no downloads; hand-computable cases | M1 onward |

Notes:

- The official `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF` repo returned **HTTP 401** from this machine, so T0 uses the `bartowski` mirror. Check each model's license before use. The OLMoE header declares `apache-2.0` `[header]`.
- Weights are **never committed**. `models/` and `*.gguf` are git-ignored. `scripts/fetch-models.sh` downloads pinned URLs and verifies the SHA-256 values in Appendix A.
- The SentencePiece tokenizer (Llama-2, TinyLlama, Mistral) is deliberately deferred. T0 and T1 share the BPE path, which keeps the tokenizer work to one algorithm.

---

## 6. Architecture

### 6.1 Repository layout

```text
swiftinfer/
├── Package.swift                 # tools 6.2, macOS 15, NO dependencies
├── AGENTS.md                     # "all documents should be in English"
├── .gitignore                    # .build/, models/, *.gguf
├── docs/
│   ├── plans/initiative.md       # this file
│   ├── CAPSTONE.md               # M10: the capstone report (what was built, measured, and not built)
│   └── guide/                    # one short chapter per milestone, in English
├── scripts/
│   ├── test.sh                   # swift test (CLT plugin path only on the Command Line Tools) + import allow-list check; `--validate` (M5) runs the Metal tests under Metal validation, then the gate
│   ├── check-validation-log.sh   # M5: the gate that scans a validation log for [GPUDebug] reports (and has its own self-test)
│   ├── check-shaders.sh          # M5, optional: offline shader lint (needs the Metal Toolchain; skips without it)
│   ├── fetch-models.sh          # pinned URLs; size and sha256 verification; `headers` mode for the OLMoE files
│   ├── gen-tokenizer-goldens.py # M3, dev-only: llama-tokenize's IDs for the golden texts, as JSON (the tests need no Python)
│   ├── gen-unicode-class-fixture.py  # M3, dev-only: llama.cpp's letter and number table, from its unicode-data.cpp
│   ├── gen-generation-goldens.py # M4, dev-only: llama.cpp's prompt IDs, last-position logits and greedy continuations, as JSON
│   ├── gen-chat-goldens.py      # M6, dev-only: the chat prompts rendered by jinja2 from each file's own template, with llama-tokenize's IDs
│   ├── gen-olmoe-goldens.py     # M7, dev-only: OLMoE's last-position logits and first 8 greedy tokens from llama.cpp
│   └── sdk-smoke/               # M11/M12: optional dev-only OpenAI Python SDK check, not part of the product
├── Sources/
│   ├── SwiftInfer/               # ONE library target; one folder per concept
│   │   ├── GGUF/                 # MappedFile, ByteReader, GGUFFile, GGUFValue, TensorInfo, GGUFError, GGUFInspect
│   │   ├── Formats/              # GGMLType, block layouts, CPU dequantization, F16/BF16
│   │   ├── Tokenizer/            # Tokenizer, Vocabulary, ByteUnicodeMap, PreTokenizer, SpecialTokenSplitter, BytePairEncoder, Detokenizer, TokenizerReport, TokenizerError; ChatPreset, ChatMessage, ChatSegment (M6)
│   │   ├── Model/                # ModelConfig, ArchSpec (llama, olmoe), ModelWeights (dense and MoE), ModelError; Captures, TrafficModel (M5)
│   │   ├── CPU/                  # CPUModel (the oracle), CPUKernels, CPUAttention, CPUGEMV, CPUMoE (M7); CPUBatchModel (M13)
│   │   ├── KV/                   # KVLayout (slots, M13), CPUKVCache (M4); MetalKVCache (M5)
│   │   ├── Metal/                # MetalContext, MetalProbe, MetalInfo, BufferViews, WeightStore, ScratchPlan, StepEncoder, MetalModel; KernelParity, ModelParity, CheckReport (`check`) (M5); Roofline (`roofline`, M9) (Swift only); BatchScratch, StepEncoder+Batch, MetalModel+Batch, KernelParity+Batch (M13)
│   │   ├── Shaders/              # *.metal as plain-text resources, compiled at runtime: Common, Embed, Norm, Gemv, Rope, Elementwise, Attention (M5), Probe (M0), Batch and BatchGemv (M13)
│   │   ├── Sampling/             # Sampler, SeededGenerator
│   │   ├── Session/              # DecoderBackend, GenerationSession (prefix reuse, M6), GenerateReport (`runGenerate`); BenchReport (`bench`, M5); ChatSession, ChatReport (`chat`, M6), AblationReport (`bench --ablation`, M6), ReplReport (`repl`, M14); BatchBackend, BatchScheduler, BatchBenchReport (M13)
│   │   ├── Support/              # small text helpers shared by the reports (number formatting)
│   │   └── Server/               # M11/M12: Socket, HTTPRequest/Response, SSEWriter, APIError, APIParams, StopMatcher, EngineHost, ChatCompletions, Responses, Server; EngineLoop (M13)
│   └── SwiftInferCLI/            # executable target; product name `swiftinfer`
└── Tests/SwiftInferTests/        # Swift Testing; Fixtures/ holds small golden JSON
```

The library and executable targets must **not** differ only by letter case (`SwiftInfer` vs `swiftinfer`): the default macOS filesystem is case-insensitive and the two `Sources/` folders would collide. The executable target is `SwiftInferCLI` with product name `swiftinfer`, the same pattern the course uses (`inference-school`).

```swift
// Package.swift as built in M0. The target/resource shape was first verified in a scratch package; the
// explicit product name follows the course's own pattern, and M0 confirmed that it builds and runs.
// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "swiftinfer",
    platforms: [.macOS(.v15)],
    products: [.executable(name: "swiftinfer", targets: ["SwiftInferCLI"])],
    targets: [
        .target(name: "SwiftInfer", resources: [.copy("Shaders")],    // .copy: SwiftPM never invokes the offline Metal compiler; the folder holds only .metal files
                swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]),   // added in M4: see D17
        .executableTarget(name: "SwiftInferCLI", dependencies: ["SwiftInfer"]),
        .testTarget(name: "SwiftInferTests", dependencies: ["SwiftInfer"]),
    ]
)
```

### 6.2 Layers

```mermaid
flowchart TD
  CLI["swiftinfer CLI"] --> Session["Generation session"]
  CLI --> Server["OpenAI-compatible server - M11, M12, M13"]
  Server --> Engine["EngineLoop and BatchScheduler - M13"]
  Engine --> Backend
  Session --> Tok["Tokenizer"]
  Session --> Sampler["Sampler"]
  Session --> Backend{"Decoder backend"}
  Backend --> CPU["CPU reference model - CPUBatchModel - the oracle"]
  Backend --> GPU["Metal model - single and batch steps"]
  CPU --> Weights["Model weights and ArchSpec"]
  GPU --> Weights
  CPU --> Formats["Tensor formats and dequantization"]
  GPU --> Kernels["Metal kernels - runtime compiled"]
  GPU --> WStore["WeightStore - mmap bound to MTLBuffer"]
  Weights --> GGUF["GGUF reader"]
  WStore --> GGUF
  Tok --> GGUF
```

One decode step on Metal. Everything between the token and the logits is encoded into a **single command buffer** with no CPU round trip.

```mermaid
flowchart TD
  T["token id and position p"] --> E["embedding row gather"]
  E --> L{"for each layer"}
  L --> N1["RMSNorm"] --> QKV["Q K V GEMV"] --> QKN["optional QK-norm"] --> R["RoPE"] --> A["append K and V to cache"] --> AT["attention over cache"] --> O["output GEMV plus residual"]
  O --> N2["RMSNorm"] --> F{"dense or MoE"}
  F -->|dense| D["gate and up GEMV, SwiGLU, down GEMV"]
  F -->|MoE| M1["router GEMV, softmax, top-k"] --> M2["gate and up GEMV for selected experts"] --> M3["SwiGLU, down GEMV per expert"] --> M4["weighted sum"]
  D --> RS["residual add"]
  M4 --> RS
  RS --> L
  L --> FN["final RMSNorm"] --> LG["LM head GEMV"] --> OUT["logits buffer, read by the CPU sampler"]
```

### 6.3 Key decisions

| # | Decision | Why | Rejected alternative |
| --- | --- | --- | --- |
| D1 | **One library target** with a folder per concept, plus one executable. Foundation and Metal only. No Accelerate, no MPS, no ArgumentParser. | No `public` boilerplate; readers see algorithms, not framework calls. Hand-rolled argument parsing is about 100 lines. | Many small modules (more access-control noise); MPS (hides the lesson). |
| D2 | **Weights stay in their on-disk GGUF format.** `mmap` the file, bind it to `MTLBuffer` with `bytesNoCopy`, and read quant blocks directly in kernels. | Verified to work (4.1). Instant load; memory equals file size; the quantization formats stay visible. | Convert to F32/F16 at load (4× to 8× memory, slow start, hides formats). |
| D3 | **Runtime shader compilation** from `.metal` resources declared with `.copy`. **Kept after Xcode and the Metal Toolchain were installed** (4.1a). | It needs nothing beyond the Command Line Tools, where SwiftPM's `.process` rule fails with `unable to spawn process 'metal'`. Math mode and language version are runtime options in `MetalContext` (`.safe` and `.version3_2` for parity work), whereas the `.process` rule compiles with fast math. The shader text stays a plain string that a reader can print. | `.process` or a prebuilt `metallib`: both work under Xcode (verified) and both would end Command Line Tools-only builds. The offline compiler is used as a lint instead (7.8). |
| D4 | **One command buffer per forward pass.** A pass is one token before M13, or a batch of tokens after it; the CPU reads the logits buffer only after the command buffer has completed. | Removes the course's per-call allocation and wait (G4). Unified memory makes the readback free. A batch that fails leaves every slot as it was (M13). | Per-layer or per-kernel commits. |
| D5 | **CPU oracle first.** Each feature lands on CPU, then Metal must match it. | The course's method; localizes bugs. | Writing Metal directly. |
| D6 | **Prefill is the decode loop first.** Batched (GEMM) prefill is optional (M9); M13 adds chunked prefill inside the batch scheduler (up to `prefillChunk` tokens per sequence per pass, beside other sequences' decode tokens). The single-sequence CLI session still prefills one token per pass. | Simple and correct; fills the KV cache as a side effect. Prompt speed equals decode speed on the session; the scheduler and `bench --batch` show the gain of chunks. | Writing a quantized GEMM up front. |
| D7 | **F32 activations and accumulation.** Weights in native quant format. KV cache F32 (F16 optional, M9). | Readable, deterministic enough for an oracle. | Mixed-precision activations. |
| D8 | **MoE routing on the GPU with indirect expert indexing.** The router kernel writes ids and weights to a buffer; expert GEMVs read the id to find their slab. | No CPU sync per MoE layer (16 per token for OLMoE). The CPU-routed variant remains the oracle. | Commit, wait, read logits, then encode experts (simple but adds 16 syncs per token). |
| D9 | **`ArchSpec`** is a small struct of flags (RoPE style, QK-norm kind, MoE gating and renormalization, tied head, biases) selected by `general.architecture`. Unknown architecture is a clear error that lists supported ones. | New architecture means one struct and one golden test, not new control flow. | Class hierarchy per architecture. |
| D10 | **Layered evidence**: unit oracles, then per-layer captures, then external golden outputs. | One layer's pass is not another's (C11). | Only end-to-end text checks. |
| D11 | **`scripts/test.sh`** wraps `swift test` (adds the CLT plugin path only when the active toolchain is the Command Line Tools) and enforces the import allow-list. | Necessary on the Command Line Tools (4.1). Under Xcode it passes no flag and works unchanged (4.1a). | Requiring Xcode. |
| D12 | **The server is hand-written HTTP/1.1 over BSD sockets**, reached through `import Foundation` `[assumed]`, with one thread per connection and blocking reads and writes. | Keeps the allow-list (Foundation and Metal only). The whole protocol fits in a few hundred lines a reader can follow. No dependencies. | SwiftNIO, Hummingbird or Vapor (dependencies that hide the protocol); `Network.framework` (a new import and a callback style that costs more to learn than it saves). |
| D13 | **One engine, one request at a time (M11/M12).** All engine access went through `EngineHost`, which held one lock; other requests waited. **Superseded for the server by D19 in M13**; the CLI's `GenerationSession` path and the ablation still use one sequence at a time. | Matched the single KV cache of v1; kept the engine small while the server was built. | Batching or per-request caches (built in M13). |
| D14 | **Unsupported means rejected.** A parameter that would change the output and that we cannot honor gets an HTTP 400 naming it. Parameters that cannot change the output (for example `user`, `store`, `metadata`) are accepted and ignored. Unknown fields are ignored. | Clients learn at once; no silent wrong answers; new SDK fields do not break us. | Ignoring everything (common in local servers) or rejecting unknown fields (breaks SDK upgrades). |
| D15 | **Two supported toolchains.** Xcode with the Metal Toolchain is the development default. The Command Line Tools stay the supported minimum. Before each milestone commit the full suite runs on both: `scripts/test.sh` on the active toolchain, then `DEVELOPER_DIR=/Library/Developer/CommandLineTools scripts/test.sh --scratch-path <a directory outside the repo>`. A step that needs an Xcode-only tool (the shader lint, `xctrace`) is optional and **skips with a visible message** when `xcrun --find` cannot find the tool, as model-dependent tests do. | Both toolchains are installed here and both passed the full suite (4.1a), so the guarantee costs one extra command. The README promises that the Command Line Tools are enough, and a reader without Xcode must not find the project broken. | Xcode only (simpler, but it quietly ends the README's promise; see D-14). Command Line Tools only (forgoes validation, linting and profiling). |
| D16 | **The CPU kernels sum in Double.** Activations and the KV cache stay Float32 between kernels; inside a kernel, a dot product, a sum of squares, the attention sums and the softmax accumulate in Double, and `exp`, `pow`, `sin` and `cos` run in Double (M4). | An oracle should be more accurate than what it is compared with, so that the order of a sum does not show up in the comparison. Cached against full-recompute logits agree to 1e-5 on the real model. Speed is not the oracle's job (31 tokens per second were measured with this). | Float32 accumulation as 7.5 first said; the Metal kernels keep it and are compared with tolerance (layer 4). |
| D17 | **Debug builds of the library are optimized:** the `SwiftInfer` target carries `-O` in the debug configuration (`unsafeFlags`, M4). | Unoptimized, one SmolLM2 step took 2.35 to 2.6 s and a real-model test run of 156 steps took 402 s; optimized, a step takes 0.03 s, as in a release build, so the real-model tests run in seconds and stay in the default run. `@_optimize(speed)` on the two hottest functions changed nothing at `-Onone` (7.35 s against 7.05 s for three steps). `unsafeFlags` is allowed because the package's only product is the executable and nothing depends on the package. Delete the line to step through a kernel in a debugger. | Real-model tests that only run on request (they would rarely run); `@_optimize(speed)`. |
| D18 | **Batch backend contract: a batch is a list of `BatchItem(slot, token, position, wantsLogits)` in one forward pass, and a sequence's logits do not depend on what else is in the batch.** Each slot owns a consecutive run of the KV cache (`[slot][layer][kvHead][position][headDim]`); the Metal batch kernels keep the single-token kernel's arithmetic and reduction order so a row is bit-identical, while `CPUBatchModel` is the reference that runs each slot's single-token step in order. | One definition covers decode batches, prefill chunks and mixed batches, and makes continuous batching a scheduling problem rather than a model rewrite. `wantsLogits` skips the output head for all but the last token of a prompt chunk. | A padded batch of full sequences (wastes compute and memory), or a per-sequence command buffer (no shared weights). |
| D19 | **Continuous batching through a single engine thread and a mailbox.** `EngineHost` submits requests to `EngineLoop`; the engine thread owns one `BatchScheduler`, takes decode tokens first, then prefill chunks in arrival order under a token budget, admits queued requests into free slots (longest shared prefix first), and publishes tokens to per-request `Ticket`s. `serve` gains `--slots` (default 4 Metal, 1 CPU), `--batch-tokens` (default 32) and `--prefill-chunk` (default 16). | The scheduler is single-threaded and easy to test; a slow or stuck client thread never blocks model work; a request that stops early is cut at the token its reader saw. Slots reserve `--ctx` positions each, so memory is predictable (`slots × 2·L·T·Hkv·dh·4` bytes). | A lock around the model (D13, one request at a time), or a scheduler per connection (shares nothing). |

---

## 7. Component designs

### 7.1 GGUF reader (`GGUF/`) · course: [P036], [P002]

- `MappedFile`: read-only `mmap`; with `Metal/BufferViews.swift`, one of the two places with `unsafe` pointers. Keeps the mapping alive for any buffer bound to it.
- `ByteReader`: bounds-checked little-endian cursor. Fields are packed with no alignment, so loads use `loadUnaligned`.
- `GGUFFile`: header (magic `GGUF`, version 3), typed metadata (`GGUFValue`: scalars, string, array), and a tensor directory (`name`, `dims` as stored, `GGMLType`, **absolute** offset, `byteCount`).
- Validation follows [P036]'s trust order and runs before any offset is used: magic and version; sane counts and string lengths; alignment is a multiple of 8; checked arithmetic for `byteCount`; every range inside the file; no overlap; no duplicate names; offsets multiples of alignment. Big-endian files are rejected with a clear message (the format cannot signal endianness, so use the byte-swapped version field as a heuristic). Two guards are this reader's own and not format rules: arrays nest at most 4 deep and hold at most 2^24 elements (each element becomes a 24-byte Swift value), and keys may be any valid UTF-8 although the spec asks for ASCII.
- `swiftinfer inspect <file> [--tensors] [--metadata]` prints the layout, parse time, architecture and hyperparameters, a tokenizer summary, the type histogram, a tensor table (grouped by block number by default, every tensor with `--tensors`), every metadata key with `--metadata`, and warnings (tied head, mixed quantization, formats this build has no CPU decoder for, bytes after the last tensor). Strings from the file are printed through an escaper, so a hostile file cannot inject terminal control sequences.

### 7.2 Tensor formats (`Formats/`) · course: [P029] to [P034]

- `GGMLType` (exists since M1): block size and bytes per block; `rowByteCount(columns:)`, which is nil when `columns` is not a positive whole number of blocks.
- F16 via Swift `Float16`; BF16 as the high 16 bits of an F32.
- CPU `dequantize(row:columns:into:)` and `dot(row:columns:with:)` for F32, F16, BF16, **Q8_0**, **Q4_0** and **Q6_K** (Q4_K and Q5_K are the M9 stretch and are refused). **As built (M9):** Q6_K follows llama.cpp's `dequantize_row_q6_K` line for line (C5): 128 low-nibble bytes, 64 high-2-bit bytes, 16 int8 scales and one fp16 `d`; a hand-built block and the real OLMoE Q4_0 file test it. Anything else, a row that is not exactly `rowByteCount` bytes, a column count that is not a positive block multiple, and a vector or output of the wrong length are typed `FormatError`s, checked before any index is computed. Sums run in Double, so the CPU path is the oracle the Metal kernels are measured against, not a bit-for-bit twin of them. `GGUFFile.withRow`, `dequantizeRow` and `dot(row:of:with:)` read one row of one tensor straight from the mapping; rows are numbered across the slabs of a 3-D tensor (C2).
- **Byte-exact fixtures** per type, in the style of [P031]'s `[0x98, 0x0F, 0x71, 0x03]`, hand-derived from the C3 and C4 formulas. The Q4_0 fixture is itself checked to decode differently under the course's adjacent-pair layout, so it can tell the layouts apart.
- **Honest error bounds.** llama.cpp's Q8_0 quantizer divides by the exact scale `d` but stores, and the decoder multiplies by, `d16`, the scale rounded to fp16. One element is therefore off by at most `d/2 + 127·|d − d16|` (about 0.562 d in the fp16 normal range), not half a step. For Q4_0 the bound is `|d|/2 + 8·|d − d16|`, and `|d| + 8·|d − d16|` for the element opposite the block's extreme, which would need code 16 and is clamped to 15.
- `ErrorMetrics` ([P034]): cosine, max absolute error, RMSE and argmax agreement, summed in Double. Ties go to the first index. A NaN is never the argmax and makes `argmaxAgrees` false, so it cannot pass as agreement.
- **Test-side reference.** `QuantReference` re-implements llama.cpp's Q8_0 and Q4_0 quantizers and a second set of decoders in Double. It shares no code with the library, so a decoder bug is a disagreement and not two copies of one mistake. Real-file checks: every Q8_0 block of the SmolLM2 file decodes like it and re-quantizes to the file's own bytes; the Q4_0 and Q8_0 embedding rows of the same OLMoE token agree under the real nibble layout and not under adjacent pairs.

### 7.3 Tokenizer (`Tokenizer/`) · course: [P037]

- Reads `tokenizer.ggml.{tokens,merges,token_type,bos_token_id,eos_token_id,pre,add_bos_token}`.
- **Pipeline:** split special tokens out of the text, **pre-tokenize**, map each piece's UTF-8 bytes through GPT-2's byte-to-unicode table, apply BPE merges by lowest rank (leftmost tie, as in [P037]), look up IDs.
- **Pre-tokenizer presets**, copied from llama.cpp `llama-vocab.cpp` `[source]`:

  ```text
  olmo:          's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
  smollm:        [ "\p{N}",  <the olmo expression above> ]    // two stages, applied in order
  ```

  Note that llama.cpp's list omits the textbook GPT-2 regex's trailing `|\s+`. Follow llama.cpp's list, not the textbook one, because gaps between matches are kept as their own pieces (next bullet). llama.cpp gives the same expression to `gpt-2` and several other names `[source]`. M3 accepts only `olmo` and `smollm`, the two the target files use: adding another is one case in `PreTokenizer`, but no file here could check it.

- **How a regex *list* is applied** `[source]` (`unicode_regex_split`): start with one piece covering the whole text. For each regex in order, **re-split every existing piece**; matches become pieces, and text a regex does not match stays as its own piece. For `smollm`, digits are split out first and the second regex then runs over every piece, including the digit pieces.
- **Implementation choice (settled at M3): a hand-written scanner over `Unicode.Scalar`**, about 70 lines, each branch quoting the part of the expression it implements. `NSRegularExpression`, the first choice here, was not built: ICU has its own idea of `\s` and `\p{L}`, it has no way to say "this piece ends here", which `smollm`'s second stage needs, and its offsets are UTF-16. Letters are the general categories L\*, numbers are N\*, and white space is the Unicode `White_Space` property (`Unicode.Scalar.Properties.isWhitespace`), which is exactly the 25 scalars llama.cpp hard-codes `[source]` `[local]`. llama.cpp does **not** use ICU: it has its own generated category table `[source]`, so **differential testing on Unicode edge cases was a hard requirement**, and M3 ran it on every scalar (Result of M3).
- **Known limitation: Unicode versions.** The Swift standard library here carries Unicode 17.0, and llama.cpp's table at the pinned commit is Unicode 15.1 `[local]`. White space agrees on all 25 scalars, and letters and numbers agree on every scalar the table assigns. 9,039 scalars assigned later (8,946 letters, 93 numbers) are letters or numbers here and "other" there. A different class changes IDs only where it moves a cut that a merge cares about: of 198,858 texts per model that put those scalars in 22 contexts, **93 differ for SmolLM2 and none for OLMoE**. The 93 are one number after two spaces. For `"  "` followed by U+10D40 (Garay digit zero, Unicode 16.0), llama.cpp gives `[216, 216, 187, 234, 130, 218]` and this code gives `[256, 187, 234, 130, 218]`, because SmolLM2 cuts every number into a word of its own first and a number llama.cpp does not know is not cut. Both decode to the same text. Kept on purpose, with a test that fails on any other difference (guide chapter 03).
- **Special tokens** `[source]` `[local]`: tokens of type unknown, control and user-defined are matched literally in the input, **longest text first**; normal, unused and byte tokens never are. The flag `parseSpecial: false` switches off **only control and unknown tokens: user-defined ones are still matched**. (This plan first assumed that the flag switches off everything. `llama-tokenize --no-parse-special` on eight spaces and on `|||IP_ADDRESS|||` showed otherwise, and the source agrees.) OLMoE has 3 control and 26 user-defined tokens (23 runs of 2 to 24 spaces, and three markers such as `|||IP_ADDRESS|||`); SmolLM2 has 17 control tokens `[header]`.
- **Bytes with no token** `[local]`: SmolLM2's vocabulary has no token for 21 byte values (0x04, 0x06, 0x13, 0x14, 0x16, 0x1D, 0xC0, 0xC1, 0xF1, 0xF2, 0xF5 to 0xFF), so a text with U+0004 cannot be written in its tokens; OLMoE's lacks only the 13 that UTF-8 cannot contain. `MissingBytePolicy` is `.error` by default and `.skip` as llama.cpp does it: the byte is dropped, but it still separates its neighbours while merging.
- **Decode:** token to bytes through the inverse map, then a streaming UTF-8 assembler that holds back incomplete sequences. Never assume each token is valid UTF-8 ([P047]'s hint). Three levels: `decodeBytes` is lossless, `decode` is strict (a typed error with the offset of the first bad byte), and `StreamingDecoder` emits U+FFFD for each maximal invalid subsequence and always equals `String(decoding:)` of all the bytes. What a token writes follows llama.cpp's `token_to_piece`: normal tokens through the inverse map, user-defined always, control and unknown only when `renderSpecial` is set.
- **Chat presets** (hard-coded; no Jinja) turn a **list of messages** (`system`, `user`, `assistant`) into **segments**: special tokens by name, and plain text that is tokenized with `parseSpecial: false` (C14). The rules come from the models' own templates. The GGUF copy was read for the single-message prompts `[header]`; the multi-turn rules came from each model's `tokenizer_config.json` `[source]`. **M6 rendered the template in each GGUF file** (not a re-fetched Hub copy) with jinja2 and committed the results, so the file the engine reads and the goldens are the same source; the Hub copies were not re-fetched to diff them.

  | Model | Rule | Prompt for one user message `{msg}` |
  | --- | --- | --- |
  | SmolLM2 (ChatML) | Each message is `<\|im_start\|>{role}\n{content}<\|im_end\|>\n`. If the first message is not `system`, **prepend** the default system message `You are a helpful AI assistant named SmolLM, trained by Hugging Face`. The generation prompt is `<\|im_start\|>assistant\n`. | `<\|im_start\|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<\|im_end\|>\n<\|im_start\|>user\n{msg}<\|im_end\|>\n<\|im_start\|>assistant\n` |
  | OLMoE | Start with `<\|endoftext\|>`. A `system` or `user` message is `<\|system\|>\n{content}\n` or `<\|user\|>\n{content}\n`; an `assistant` message is `<\|assistant\|>\n{content}<\|endoftext\|>\n`. The generation prompt is `<\|assistant\|>\n`. There is no default system message. | `<\|endoftext\|><\|user\|>\n{msg}\n<\|assistant\|>\n` |

  The OLMoE newlines depend on Jinja's `trim_blocks` handling (a newline after a block tag is dropped, one after `{{ }}` is kept). That derivation was by hand; **M6 confirmed all six prompts with jinja2 3.1.6** and committed them as goldens (`chat-goldens.json`). One refinement came out of the real files: OLMoE's vocabulary has **no** `<|system|>`, `<|user|>` or `<|assistant|>` token (its only control token is `<|endoftext|>`, type 3), so those markers are ordinary text and are tokenized, while SmolLM2's `<|im_start|>` and `<|im_end|>` are control tokens and are inserted by ID (7.3, C14).

### 7.4 Model config and weights (`Model/`) · course: [P035], [P036]

- `ModelConfig` is read from metadata: `{arch}.block_count`, `context_length`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `head_count_kv`, optional `attention.key_length`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `rope.dimension_count`, and for MoE `expert_count`, `expert_used_count`, optional `expert_feed_forward_length`, `expert_weights_scale`. Missing required keys are errors, not defaults.
- `ModelWeights` binds tensors **by name** and validates each one's dims and type against what the config implies. Orientation is never inferred from equal dimensions ([P035]'s rule). Names (all `[header]`): `token_embd.weight`, `output_norm.weight`, optional `output.weight`, and per block `attn_norm`, `attn_q/k/v/output`, optional `attn_q_norm`/`attn_k_norm`, `ffn_norm`, then either dense `ffn_gate/up/down` or MoE `ffn_gate_inp` plus `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`.
- **As built (M7), `ModelConfig`:** `olmoe` adds `expert_count`, `expert_used_count`, optional `expert_feed_forward_length` (default `feed_forward_length`) and `expert_weights_scale` (default 1). `expert_weights_norm = true` is refused, because llama.cpp's `olmoe` graph hard-codes `norm_w = false`; a dense `llama` file that carries `expert_count` is refused for the same reason. `ArchSpec` gained `qkNorm` (`none`, `wholeVector`), `hasExperts` and `renormalizeExpertWeights`, so the skeleton has one switch and not one per architecture.
- **As built (M4), `ModelConfig`:** the required keys are `block_count`, `context_length`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.layer_norm_rms_epsilon` and `rope.freq_base`; `head_count_kv` absent means as many KV heads as heads `[assumed]`, `attention.key_length` absent means `embedding_length / head_count`, and `rope.dimension_count` absent means the head dimension `[assumed]` until M7 meets the OLMoE files, which have none. SmolLM2 gives 30 blocks, width 576, 9 heads over 3 KV heads, head dimension 64, feed-forward 1,536, context 8,192, base 100,000, 64 rotated features, epsilon 1e-5. D14's rule applies to the loader too: a key that would change the output and that the engine does not implement is a typed error naming it (`logit_scale`, `residual_scale`, `embedding_scale`, `attention.scale`, `attn_logit_softcapping`, `final_logit_softcapping`, a `rope.scaling.type` other than `none`, a `rope.scaling.factor` other than 1, a `value_length` other than the head dimension). Counts are bounded, so a corrupt file cannot ask for a terabyte cache.
- **As built (M4), `ModelWeights`:** every matrix must have dims exactly `[columns, rows]` (a transposed one is an error even when it is square), the three norms of a block and the output norm must be F32 and finite, every matrix must be in a format with a CPU decoder, the vocabulary size is the embedding's row count (and equals `llama.vocab_size` when the file has that key), an absent `output.weight` means the tied head (C9), and **every tensor of the file must be used**: a file with a tensor the engine does not know is a model it would run wrongly (`unexpectedTensor`, which names it).

### 7.5 CPU reference model (`CPU/`) · course: [P035], [P039], [P040]

```swift
protocol DecoderBackend {
    var vocabularySize: Int { get }     // M4: the session checks it against the tokenizer
    var capacity: Int { get }           // M4: positions the cache can hold
    var cachedLength: Int { get }       // M4: positions cached now
    /// Runs one token at `position`, appends K and V for every layer, returns logits [vocab].
    mutating func step(token: Int, position: Int) throws -> [Float]
    /// Forget everything after `length` cached positions (prefix reuse, rollback). M4: it throws on a length it cannot honor.
    mutating func truncateCache(to length: Int) throws
}
```

- Plain loops, Float32 between kernels and **Double inside them** (D16; this text first said Float32 accumulation). Rows of a GEMV run through `DispatchQueue.concurrentPerform`: each row's dot product is computed by one thread in a fixed order, so results do **not** depend on thread count (a test compares 1 worker with 2, 3, 7, 12, 53, 200 and the default, bit for bit). This is the one place a pointer is shared between threads (12).
- A step that fails half way (a decoder error in layer 17, say) truncates the cache to the length it started with, so that a failed step leaves no trace.
- **As built (M7), the MoE step:** after the attention norm, Q and K are whole-vector RMSNormed (`attn_q_norm`/`attn_k_norm`, plan C7) and then rotated with NEOX; the feed-forward is `cpuMixtureOfExperts` (7.7). The captures gain `ffn_moe_topk`, `ffn_moe_weights` and `ffn_moe_out` for a MoE layer, so `CaptureName.sequence(layerCount:mixtureOfExperts:)` describes both.
- **Named captures** (built in M5, in `Model/Captures.swift`, the one place that spells the names) use llama.cpp's own callback names where they exist. A step hands them, in the order it computes them, to a closure: `inp_embd`; then, for each layer and with the layer after a dash (`Qcur-3`), `attn_norm`, `Qcur` and `Kcur` (both after RoPE), `Vcur`, `attn_context` (this engine's own name: the attention output, before the output projection), `ffn_inp` (the stream after the attention), `ffn_norm`, `ffn_act` (this engine's own name: `silu(gate) * up`, before the down projection) and `l_out`; then `result_norm` and `result_output`. That is 3 + 9 per layer, 273 per token for SmolLM2. The CPU model and the Metal model both hand them out, and comparing the two lists from the front names the first wrong kernel (7.8). The MoE names (`ffn_moe_topk`, `ffn_moe_weights`, `ffn_moe_out`) arrive with M7. M5 did not need llama.cpp's `eval-callback` example (it exists `[source]`; its binary name and output format are `[assumed]`), because the CPU oracle is the reference for the Metal model; it has not been tried.

### 7.6 KV cache (`KV/`) · course: [P022] to [P025], [P024]

- **Layout:** `[slot][layer][kvHead][position][headDim]` (M13 adds the slot), F32, preallocated for `capacity` positions per layer and slot. Slot 0 of a one-slot layout is exactly the layout of M4 to M12 (`slotCount` defaults to 1); `slotStride` is zero times added when there is one slot. Head-major makes each head's K and V streams unit-stride for the attention kernel. This is the choice [P024] asks you to justify by measurement; M6 includes that experiment. Layout lives behind `offset(slot, layer, head, position)` (and the slot-0 `offset(layer, head, position)`) and constants passed to kernels, so it can change in one place. **As built (M6):** `KVLayoutStyle` names both orders, and the layout carries four strides (slot, layer, head, position) that the batch kernels receive as arguments, so there is one kernel for both orders. The measured comparison is in the M6 result and the guide: head-major is 5 to 11% faster in the cached step at T = 64 to 2,048, and stays the default. **As built (M13):** `slotCount`, `slotStride` and `bytesPerSlot` are part of `KVLayout`; `MetalKVCache` keeps one length per slot and `CPUBatchModel` one `CPUModel` (and its cache) per slot.
- **Invariants** from [P022]: sequential positions; capacity checked **before** any mutation; K stored after RoPE, V unrotated; append happens before attention so a token attends to itself ([P040]).
- **Budget** printed at startup: `S · 2 · L · T · Hkv · dh · b` for `S` slots. OLMoE: 256 KiB per token per slot, so **1 GiB at 4,096 tokens** (MHA gives no GQA saving); four slots of 4,096 positions are 4 GiB. SmolLM2: 45 KiB per token per slot.
- **As built (M4):** `KVLayout` holds the one `offset(layer:head:position:)` and the budget (`budgetBytes`, `bytesPerPosition`); `CPUKVCache` holds the F32 arrays and a per-layer count. `append` checks everything before it writes: sequential position, capacity, the length of the key and of the value, the layer. `truncate` can only shorten. SmolLM2: 46,080 bytes per position, 180 MiB at 4,096 positions, and a test makes the formula equal the allocated bytes. Layers are kept in step: `length` is the smallest count, and the model repairs a half-finished step (above).
- **Prefix reuse (built in M6):** the session remembers the cached token IDs (`cachedTokenIDs`) and, for a new prompt, keeps the longest common prefix but never the whole prompt (`min(n, prompt.count - 1)`), cuts both the backend and its own record back to it, and prefills only the rest. `prefill` returns the logits and the reused count; `GenerationResult.cachedTokens` carries it into every report. A warm prefill gives a cold run's logits bit for bit on the tiny models, on both backends; a chat's second turn reused 60 of 76 prompt tokens (M6 result).
- **Ablation:** `--no-kv-cache` sets `GenerationRequest.usesCache = false`; the session then empties the cache and reruns the whole sequence for every generated token. `bench --ablation` measures one cached step against one full recompute at T = 64, 256 and 1,024, which shows the same O(T) against O(T²) law without waiting for a full quadratic generation. The modeled cache reads are reported by `generate` and `bench`, labeled modeled, and account for the reruns when the cache is off.

### 7.7 MoE (`CPU/`, `Metal/`) · no course lesson; adapts [P008] and [P035]

- **Data:** router `[n_embd, n_expert]` F32. Experts are stacked 3-D tensors (C2). `slabBytes = rows × rowBytes(cols)`; `base(e) = tensorOffset + e × slabBytes`, computed in 64-bit.
- **Algorithm:** section 4.4. Ties in top-k resolve to the **lowest expert index** (a deterministic choice we test; llama.cpp's tie behavior is `[assumed]`).
- **Metal kernels:**
  - `moe_router_topk`: one threadgroup; softmax over `n_expert`, then k rounds of arg-max; writes `ids[k]` (UInt32) and `weights[k]` (Float).
  - `gemv_*_experts`: grid `(rows, k)`; each threadgroup reads `ids[slot]` to locate its slab. Gate and up share the input `x`; down reads per-slot hidden state.
  - `moe_combine`: `out = residual + Σ_k w[k] · y[k]`.
- **Observability:** `--trace-moe` prints selected experts and weights per layer and token, and an expert-usage histogram at the end. A byte report contrasts bytes **read** per token with bytes **resident**.
- **Not in scope:** shared experts, sigmoid or group-limited gating, expert offloading and caching (llama.cpp has a MoE cache; noted as future work), and token-grouped (sorted) prefill.
- **As built (M8), the Metal side:** `MetalModel` binds the router and the three expert tensors and runs the per-layer ids and weights in shared scratch slots; `moe_router_topk` routes one token, the expert GEMVs read the id on the GPU, and `moe_combine` forms the branch before the residual. The QK-norm is `rmsnorm` into separate buffers, NEOX RoPE is the M5 kernel, and the trace is read after the one command buffer. A tiny model's captures, ids and weights, and 32 greedy tokens agree with the CPU, and so do 32 tokens of the real file.
- **As built (M7):** `ModelWeights` binds the router (F32, enforced) and the three 3-D expert tensors, whose dims it checks exactly; `TensorInfo.expertSlab(e)` is a 2-D view of one expert (no bytes move), and the CPU GEMV reads it like a dense matrix. `cpuRoute` does the softmax in Double, selects top-k by (probability descending, id ascending), renormalizes only when the architecture asks (olmoe does not), applies `expert_weights_scale` when it is neither 0 nor 1, and rejects non-finite logits. `cpuMixtureOfExperts` computes each selected expert's `silu(gate x) * (up x)` through `down` and combines them into the residual. `CPUModel.onMoE` hands every route to `--trace-moe`, which prints one line per layer and position and an expert-usage histogram at the end; the trace is collected and printed after the text so that standard output stays clean. The Metal backend refuses a MoE file at load with a message that names M8.
- **Why prefill differs:** with many tokens nearly every expert is touched, so the decode-time bandwidth saving disappears. A real MoE prefill groups tokens by expert. v1 sidesteps this by prefilling token by token (D6) and documents the issue in the guide.

### 7.8 Metal backend (`Metal/`) · course: [P004], [P009], [P010], [P012], [P015], [P019], [P023], [P041], [P042]

- **`MetalContext`:** device, queue, one library built by concatenating the `.metal` resources (a shared header first), and a pipeline cache. Compile with **`mathMode = .safe`** during parity work; flipping to fast math is a measured experiment ([P011], [P034]). **As built (M5):** it also counts the command buffers it has committed (`commandBuffersCommitted`), which is how the tests confirm one per token. The library holds 18 kernels: the 15 of the model and the 3 probe kernels of M0. **M8**: 24 kernels, adding `moe_router_topk`, `moe_combine` and the four expert GEMV variants; the standard suite is 36 checks and the validation gate has 14 twins. **M9**: 28 kernels / 723 lines, 40 checks. **M13**: 52 kernels / 1,575 lines, 84 checks (40 single-token and 44 batch), 19 twins and 22 validation reports. `MetalContext.pipeline(_:constant:)` builds a pipeline with function constant 0 set to a `uint`; `gemv_*_batch` uses it for `GEMV_TILE` (1, 2, 4 or 8) so the tile is a compile-time number, cached per `(kernel, value)`.
- **`WeightStore`:** mmap → `MTLBuffer` (`bytesNoCopy`, `.storageModeShared`, length rounded to the 16 KiB page). If a file ever exceeds `maxBufferLength`, split into chunks on tensor boundaries (documented; needed only for T3-class models). Each tensor resolves to `(buffer, byteOffset, type, rows, cols)`. All byte offsets are **64-bit** in kernel arguments. **As built (M5):** one buffer for the whole file, created with `.hazardTrackingModeUntracked` because nothing ever writes it; a file longer than `maxBufferLength` (19,169 MiB here) is a typed error, and the chunked variant was not built, since SmolLM2 is 138 MiB and the plan's OLMoE files are about 7 GB. A tensor is a `WeightBinding` of buffer, byte offset, format, rows and columns, and the kernel receives the buffer already offset to the tensor's first byte.
- **`ScratchPlan`:** every activation buffer is allocated once at startup from a static plan ([P041]): `x`, `xn`, `q`, `k`, `v`, `attn`, `ffnGate`, `ffnUp`, `logits`, plus for MoE `routerLogits`, `ids`, `weights`, `expertHidden[k]`, `expertOut[k]`. **As built (M5):** 13 buffers, sized from the model's shape: `x`, `xn`, `q`, `k`, `v`, `attended` (the plan's `attn`), `projected` (the output of either projection back to the stream), `gate`, `up`, `hidden` (`silu(gate) * up`), `logits`, and the RoPE `cosines` and `sines` of the current position. The MoE buffers arrive with M8.
- **Encoding:** one compute encoder per token, serial dispatch type (each dispatch sees the previous one's results). After completion, check `status` and `error`. **As built (M5):** `StepEncoder` holds the command buffer and the encoder and has one method per kernel; `MetalModel` and the kernel tests call the same methods. A step is **1 + 16 per layer + 2 = 483 dispatches** for SmolLM2 (counted by the encoder and asserted by the tests; section 10 had guessed about 425), in one command buffer, and a failed step leaves the cache where it was. The RoPE cosines and sines of the position are worked out on the CPU in Double, rounded once to Float, and shared by every layer.
- **Capture mode:** a slow diagnostic mode runs each kernel in its own command buffer and copies named intermediates back, so the first divergence from the CPU oracle can be located ([P042]). **As built (M5):** the unit is the capture, not the kernel. At each named capture (7.5) the work so far is committed and waited for, the buffer is copied out and a new command buffer begins, so a captured SmolLM2 step commits 273 + 1 command buffers instead of one; the logits are the same bits as without a capture closure. `swiftinfer check FILE` and the `bench` parity row compare the two models' lists from the front and report the first capture out of tolerance, with its position, element and ratio to the tolerance.
- **Shader startup cost:** the full library's compile time is `[assumed]` small. M0 measured only the three probe kernels (R6); M5 measures the real set. Mitigations: lazy pipelines, per-feature libraries, `MTLBinaryArchive` (stretch). **Measured (M5, release build):** the 18-kernel library compiles in 61 ms and its pipelines in 2 ms in a fresh `metal-info` process, in 20 ms and 0 ms for source text the system has not seen, and in 1 ms in `generate` and `bench` (the system caches libraries by their text). Nothing needs a mitigation.
- **Shader lint (M5, optional):** `scripts/check-shaders.sh` compiles the same concatenated source that `MetalContext` builds, with `xcrun metal -std=metal3.2 -fmetal-math-mode=safe -Wall -Wextra -Werror`, and links it with `xcrun metallib`. This was done by hand on the M0 shaders (4.1a). It adds a warnings-as-errors check that the runtime path does not have; the runtime path stays the product path (D3). To keep one source of truth for the concatenation order, the script should get the text from `swiftinfer` (for example a `shader-source` subcommand) and not repeat the rule in shell. It skips with a message when `xcrun --find metal` fails. **As built (M5):** exactly that, with a `--self-test` that shows the lint rejecting a shader that has an unused variable; on the Command Line Tools it prints "SKIPPED" and exits 0, and says that nothing was checked.
- **Batched step (M13):** `StepEncoder+Batch.swift` wraps 13 row-indexed kernels in `Batch.metal` and 11 tiled GEMV/expert kernels in `BatchGemv.metal`; `MetalModel+Batch.swift` encodes the whole batch into **one command buffer** and allocates `BatchScratch` lazily on the first `stepBatch`, so a model that only runs one sequence pays nothing for it. Dispatch counts do not depend on batch size: `1 + 16·L + 3` for a dense model (embedding, the 16 dispatches per block, gather of rows that want logits, final norm and output head), or `1 + 16·L + 3` for MoE with one dispatch per expert projection regardless of `used`; the single-token step is `1 + 16·L + 2`. The GEMV reads each weight row once per tile of `GEMV_TILE` vectors; a batch wider than 8 uses more threadgroups in the grid's y dimension and re-reads the weights (still no extra dispatch). A ragged last tile repeats the batch's last vector for the missing lanes and stores nothing for them. `gather_rows` skips the output head for prompt tokens that want no logits. The tests compare every row of every batch with the single-token kernel's output with `==`, and compare dispatch counts, one command buffer, refusal rollback and the 4,096-position limit. `swiftinfer check` now runs 84 checks: 40 single-token and 44 batch checks across the formats, MoE pairs, both cache layouts and ragged shapes.
- **Validation gate (M5):** the kernel tests also run with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 OS_ACTIVITY_DT_MODE=YES` (4.1a), through `scripts/test.sh` (the flag is named at M5), which fails if `[GPUDebug]` appears in the output, because a violation does not fail the command buffer. Every kernel family gets a deliberate out-of-bounds twin in the tests (the probe's `past_the_end` kernel is the model) to prove that the gate can fire; the real kernels must produce no message. This matters most for the quantized GEMVs, which index raw blocks with 64-bit offsets (R7). **As built (M5):** the flag is `scripts/test.sh --validate`, which runs the tests whose names contain "Metal" and hands the log to `scripts/check-validation-log.sh`. The gate fails when a banner is missing (validation was not on), when a report is redacted, when a `[GPUDebug]` line names a kernel that is not a twin or names none, when the process aborted, when a twin announced itself on standard error and no report names it, and when fewer than 11 twins announced themselves. A twin is a copy of a real kernel taken from the bundled shader text, named `twin_<kernel>`, with its bounds guard cut out (or, for `rmsnorm` and `attention_decode`, which have no guard, launched with a forged size). There are 11, and the f16 and bf16 siblings are covered by a test that their guards equal the f32 sibling's. A twin that overruns writes into slack that holds a sentinel byte, so that the test can also see the damage without validation. The real kernels are launched past their grid as well, to show that their guards hold.

Kernel catalogue:

| Kernel | Dispatch shape | Notes / lesson |
| --- | --- | --- |
| `embed_row_{f32,f16,bf16,q8_0}` | one thread per feature of the row (M5: the grid is `n_embd`) | Dequantize one row of `token_embd`. [P013] |
| `rmsnorm` | one threadgroup, simd and threadgroup reduction | F32 gamma. [P010] M5: up to 256 threads, a multiple of 32. |
| `rmsnorm_{whole,heads}` | per Q/K vector or per head | QK-norm (C7). Not built in M5; it arrives with OLMoE (M7, M8). |
| `gemv_{f32,f16,bf16,q8_0}` | one simdgroup per output row, 4 rows per threadgroup | Lane `i` handles element `i` of each 32-block, then `simd_sum`. Baseline for M9 tuning. [P004] M5: the bf16 kernels are an addition to the plan's three formats, a few lines each, so that the bf16 format has a kernel and a test instead of an error. |
| `rope_{norm,neox}` | thread per rotated pair | C6. [P015] M5: grid (pairs, heads), in place; the angles are worked out on the CPU in Double and passed as two buffers. |
| `kv_append` | thread per element | Writes rotated K and raw V. [P022] |
| `attention_decode` | one threadgroup per query head, 128 threads | Scores in threadgroup memory, so `ctx ≤ 4096` in v1 (16 KiB of the 32 KiB limit); longer needs online softmax ([P019]). GQA by integer division. [P023] M5: the scores are in **host-sized** threadgroup memory (`setThreadgroupMemoryLength`, rounded up to a multiple of 16), not a static array, because shader validation doubles static threadgroup memory (4.1a); `StepEncoder.maximumContext` keeps the limit of 4,096 as a host policy. |
| `embed_row_q4_0` | one thread per feature | The Q4_0 embedding of the OLMoE Q4_0 file (M9, C4). |
| `gemv_q4_0`, `gemv_q6_K` | one simdgroup per row, four rows per threadgroup | M9: Q4_0 (C4) and the Q6_K output head (C5, C10). Q6_K has no embedding or expert kernel: it is an output-head format here. |
| `gemv_q4_0_experts` | as `gemv_q8_0_experts` | M9: the Q4_0 expert slabs. |
| `swiglu`, `add_residual` | thread per element | [P008], [P011] |
| `moe_router_topk`, `gemv_*_experts`, `moe_combine` | see 7.7 | New |
| `embed_row_*_batch`, `rmsnorm_batch`, `rope_*_batch`, `kv_append_batch`, `attention_batch`, `gather_rows` | see `Batch.metal`; one dispatch for the whole batch, grid gains the batch dimension | M13: each row uses the single-token kernel's arithmetic and thread grouping; `attention_batch` has one threadgroup per (query head, item) and sizes the scores to the batch's largest position. |
| `gemv_*_batch`, `gemv_*_experts_batch`, `moe_router_topk_batch`, `moe_combine_batch` | one simdgroup per output row, grid `(ceil(rows/4), ceil(batch/GEMV_TILE))`; expert grid `(ceil(rowsPerExpert/4), batch * used)` | M13: `GEMV_TILE` is function constant 0 (1, 2, 4 or 8) so accumulators stay in registers and a batch of one costs the single-token GEMV; builders without the constant default to 8 (the validation twins). |

### 7.9 Sampling and session (`Sampling/`, `Session/`) · course: [P038], [P040]

- `Sampler` reuses [P038]'s fixed order: rank by (logit descending, id ascending), top-k, stable softmax, top-p, renormalize, seeded draw. Greedy draws nothing.
- `GenerationSession` owns tokenizer and backend; the sampler is built for each request. Stops on EOS, `--max-tokens`, or a full context. Streams decoded text as it arrives. Reports prefill and decode separately ([P044]).
- **Library contract** shared by `generate`, `chat` and the server: a request is `(promptTokens, maxNewTokens, SamplingParams)` plus `renderSpecial`; a per-token callback returns `false` to cancel; the result carries a `FinishReason` (`eos`, `length`, `contextFull`, `cancelled`) and the counts `promptTokens`, `cachedTokens` (the reused prefix; from M6) and `completionTokens`.
- **As built (M4):** prefill is the decode loop (D6). The token sampled last is never fed back, so the cache holds the prompt and all generated tokens but the last. The end-of-sequence token is neither delivered nor counted. **Only the model's `eos` ID ends a generation**; llama.cpp ends on a longer list of end-of-generation tokens, which M6's chat loop may need to match. A prompt longer than the cache, an empty prompt and a negative limit are typed errors raised before the first step. The streaming decoder (7.3) turns tokens into text, and what it still holds when generation stops is written out last (an unfinished character becomes U+FFFD), so the text equals the decoded IDs.
- **As built (M6):** `prefill(_:reuseCache:)` is the public step that both `generate` and `chat` use; it returns the last token's logits and the reused count. `cachedTokenIDs` is kept in step with the backend (a mismatch is cut back to the shorter side rather than stepped at the wrong position), `resetCache` empties both, and a step that fails leaves both unchanged. `GenerationRequest` gained `usesCache`; `GenerationResult` gained `cachedTokens`. The chat itself is `ChatConversation`, which appends the user's message, renders the conversation with the preset, generates, and appends the reply **as text**; `ChatReport.runChat` is the REPL (stdin/stdout, `/exit`, `/reset`) and returns the transcript.
- **Prefix-reuse rule:** take the longest common prefix `n` of the cached token IDs and the new prompt, but never reuse the whole prompt: reuse `min(n, prompt.count - 1)` so that the last prompt token is always run again and its logits exist. Reuse is by **token IDs, not text**: re-rendered assistant text may tokenize differently from what was generated, which only shortens the common prefix. Test: a warm run and a cold run give identical logits.

### 7.10 CLI (`SwiftInferCLI/`)

```text
swiftinfer metal-info                                   # device, limits, bandwidth, dispatch cost
swiftinfer inspect  <model.gguf>                        # metadata, tensors, warnings
swiftinfer tokenize <model.gguf> "text" [--ids] [--no-parse-special] [--no-bos] [--skip-missing-bytes] [--stdin]
                                                        # one line per token; --ids prints llama-tokenize's list format
swiftinfer tokenize <model.gguf> --info                 # what the file's tokenizer contains
swiftinfer generate <model.gguf> --prompt "..." [--max-tokens N] [--backend cpu|metal]
            [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--no-kv-cache] [--trace-moe]
                                                        # Built through M7: all of these. It also has
                                                        # --no-parse-special and --special. The text goes to standard output,
                                                        # the report to standard error; --no-kv-cache is the M6 ablation.
swiftinfer serve    <model.gguf> [--host 127.0.0.1] [--port 8080] [--backend cpu|metal] [--preset smollm2|olmoe]
            [--ctx N] [--slots N] [--batch-tokens N] [--prefill-chunk N] [--model-name NAME] [--api-key KEY]
            [--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--max-body BYTES] [--log-bodies]
                                                        # M11 built: GET /v1/models, POST /v1/chat/completions (JSON and SSE),
                                                        # M12 added POST /v1/responses; M13 adds continuous batching slots
                                                        # (default 4 Metal, 1 CPU), batch token budget 32 and prefill chunk 16.
swiftinfer chat     <model.gguf> [--preset smollm2|olmoe] [--max-tokens N] [--backend cpu|metal]
            [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--no-kv-cache]
                                                        # M6 built: a conversation on standard input and output; replies on stdout, a
                                                        # per-turn report (reused and prefilled tokens) on stderr; /exit, /reset
swiftinfer repl     <model.gguf> [--preset smollm2|olmoe] [--max-tokens N] [--backend cpu|metal]
            [--temp T] [--top-k K] [--top-p P] [--seed S] [--ctx N] [--no-kv-cache] [--system TEXT]
                                                        # M14 built: an interactive, ollama-like REPL; the reply streams to stdout
                                                        # token by token; /help, /show, /set KEY VALUE, /clear, /bye; """ toggles
                                                        # multiline input; prompts and statistics on stderr only on a terminal
swiftinfer check    [model.gguf] [--prompt "..."] [--tokens N]
                                                        # M5 built: kernel-vs-oracle parity on random data; with a model, also every named
                                                        # capture of the first N tokens in both models, in order. Exit status 1 on failure.
swiftinfer bench    <model.gguf> [--prompt "..."] [--tokens N] [--backend metal|cpu] [--ctx N]
            [--kv-layout headMajor|tokenMajor] [--ablation] [--ablation-sizes 64,256,1024]
            [--batch 1,2,4,8,16] [--prefill-tokens N]
                                                        # M5 built the timing report; M6 added the layout choice, the per-step
                                                        # ablation table, and modeled cache-read totals; M13 added --batch: the
                                                        # tokens/s of B sequences in one forward pass, a parity check against the
                                                        # single-token step, and prefill in chunks (last-token logits compared)
swiftinfer shader-source                                # M5 built: the Metal source exactly as the library compiles it (check-shaders.sh uses it)
```

Quick start after M4 (CPU only):

```sh
scripts/fetch-models.sh get smollm2-135m-q8
swift run -c release swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf \
    --prompt "Once upon a time" --max-tokens 64
```

Quick start after M5:

```sh
scripts/fetch-models.sh get smollm2-135m-q8
swift run -c release swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf \
    --prompt "Once upon a time" --max-tokens 64 --backend metal
```

Quick start after M11:

```sh
swift run -c release swiftinfer serve models/SmolLM2-135M-Instruct-Q8_0.gguf --backend metal &
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "smollm2-135m-instruct-q8_0", "messages": [{"role": "user", "content": "Say hi."}], "max_completion_tokens": 16}'
```

Any OpenAI SDK works by pointing its base URL at `http://127.0.0.1:8080/v1` with any API key string; the server ignores the key unless `--api-key` is set.

### 7.11 OpenAI-compatible server (`Server/`) · extension, M11 to M13 · no course lesson

The engine knows nothing about HTTP. `Server/` is a thin layer over `GenerationSession` (7.9) and the chat presets (7.3). The wire shapes are in section 4.5 (W1 to W10), with checked examples in [Appendix C](#appendix-c-openai-wire-examples).

**Files**, one concept each: `Socket` (listen, accept, read, write-all, timeouts), `HTTPRequest` (incremental parser), `HTTPResponse` (fixed and chunked bodies), `SSEWriter`, `Router`, `Models`, `ChatCompletions`, `Responses`, `APIError`, `StopMatcher`, `EngineHost`.

**Transport (D12).**

- Bind `127.0.0.1` by default; `--host 0.0.0.0` is explicit. No TLS: put a reverse proxy in front if the port is exposed.
- Parse the request line and headers, then read exactly `Content-Length` bytes (W10). Limits: 16 KiB of headers, 4 MiB of body (`--max-body`), 15 s read timeout. Two different `Content-Length` values, or `Content-Length` together with `Transfer-Encoding`, is a 400 (request-smuggling guard).
- Every response ends with `Connection: close`. Streaming responses use chunked encoding, built so that **each SSE event is a single `write`** (chunk header and payload in one buffer). Set `TCP_NODELAY`; without it small writes may wait on Nagle's algorithm `[assumed]`.
- A vanished client must be an `EPIPE` error, not a crash (`SO_NOSIGPIPE` on macOS `[assumed]`). A failed write while streaming **cancels the generation** (7.9) and frees the engine.
- Unknown path: 404. Known path with the wrong method: 405 with an `Allow` header. `Expect: 100-continue`: answer `100 Continue` immediately (W10).
- Optional `--api-key`: compare the `Authorization: Bearer` token with a constant-time loop; a mismatch is a 401 with `code: invalid_api_key`. Without the flag the header is ignored, because SDKs always send one.

**Concurrency (D13).** One accept loop and one thread per connection (at most 64). A connection thread parses, validates, renders and tokenizes **without** touching the engine, then takes `EngineHost`'s lock for the generation only. `EngineHost` owns the backend, the KV cache and the cached token IDs, so it is the only shared mutable state (R9). When more than `--max-waiting` requests are queued (default 8), new ones get 503 `server_busy`. A slow reader would block the engine, so `SO_SNDTIMEO` of 30 s turns it into a disconnect.

**As built (M13): the lock became a mailbox (D19).** A connection thread still parses, validates, renders and tokenizes without touching the engine; `EngineHost.generate` then submits a `GenerationRequest` to `EngineLoop` and waits on its `Ticket`. One engine thread owns the `BatchScheduler` and the model, runs one `step()` per forward pass for every running request, and pushes each token's text to the ticket; a reader that stops early cancels its request and `EngineHost` cuts the returned result at the token its callback saw. The engine never waits for a socket. `--slots` sets the number of concurrent requests (default 4 on Metal, 1 on the CPU), `--batch-tokens` the tokens in one pass (default 32 or the slots if more), `--prefill-chunk` the most prompt tokens of one request per pass (default 16). Requests beyond the slots wait in the scheduler's FIFO queue; the KV cache is `slots × --ctx` positions, printed at start-up. The old sentence about a 503 above 8 waiting requests was never built: the server bounds connections at 64 and the scheduler queue is FIFO without a separate limit. M13's engine tests are in `EngineHostTests` (mailbox, early stop, failure isolation, shutdown) and `ServerTests.concurrentConnections` (four connections over three slots get the solo replies).

**From request to engine.**

1. Validate against the parameter policy below (D14). Resolve sampling as request value, else server default (`--temp`, `--top-k`, `--top-p`), and **echo the effective values** in the response.
2. Build messages. Chat: `developer` becomes `system`; `content` is a string or a list of `{type: "text"}` parts. Responses: `instructions` becomes a leading `system` message; `input` is a string (one `user` message) or a list of easy messages.
3. Render with the preset (7.3), chosen from `general.architecture` and `tokenizer.ggml.pre` and overridable with `--preset`; an unknown model is an error that lists the presets. Tokenize. If the prompt does not fit the context the answer is 400 `context_length_exceeded`; otherwise clamp the generation limit to the remaining context. The limit comes from `max_completion_tokens`, else `max_tokens`, else `max_output_tokens`, else `--max-tokens` (default 512).
4. `EngineHost.generate`: submits the prompt and parameters to the engine thread; the scheduler reuses the longest prefix a slot already holds, prefills in chunks beside other requests, and decodes with the sampler seeded from `seed` when given (7.12).

**Streaming text.** Token bytes pass through the UTF-8 assembler of 7.3, so no event splits a code point. `StopMatcher` then applies `stop`: it holds back the longest tail of the pending text that could still grow into a stop string, emits the rest, and on a match emits the text before it and finishes with `stop`. On EOS or the length limit it flushes the held text. The stop string itself is never sent. Streamed deltas concatenated equal the non-streamed text; that is a tested invariant.

**Finish reasons and usage.** EOS or a stop string means `finish_reason: "stop"` (Responses: `completed`). The token limit or a full context means `length` (Responses: `incomplete` with `incomplete_details.reason: "max_output_tokens"`). Usage reports prompt, completion and **`cached_tokens`**, the reused KV prefix, which makes the KV cache visible to API clients.

**Stream shapes.** Chat Completions: a first chunk with `delta: {role: "assistant", content: ""}`, one chunk per text piece, a last chunk with an empty `delta` and the `finish_reason`, the optional usage chunk, then `data: [DONE]`. Responses: the nine events of W7, each as `event:` plus `data:`.

**Errors.** Always the W8 envelope: 400 invalid input, 401 key, 404 route or model, 405 method, 411 or 413 framing, 500 internal, 503 busy. After streaming has begun the status line is already sent, so a failure becomes `data: {"error": {...}}` (Chat) or an `error` event followed by `response.failed` (Responses), and then the stream ends.

**Parameter policy (D14).**

| Class | Chat Completions | Responses |
| --- | --- | --- |
| Honored | `model` (see below), `messages`, `stream`, `stream_options.include_usage`, `max_completion_tokens`, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `n` = 1 | `model`, `input`, `instructions`, `stream`, `max_output_tokens`, `temperature`, `top_p` |
| Extensions | `top_k` | `top_k`, `seed` |
| Accepted, no effect | `user`, `store`, `metadata`, `service_tier`, `parallel_tool_calls`, `prompt_cache_key`, `safety_identifier` | the same, plus `truncation: "disabled"` |
| Rejected: 400 naming the field | `tools`, `tool_choice` (other than `none` or `auto`), `functions`, `function_call`, `response_format` (other than `text`), `logprobs`, `top_logprobs`, `logit_bias`, non-zero `frequency_penalty` or `presence_penalty`, `n` above 1, `audio`, `modalities` beyond text, `prediction`, `web_search_options`, `reasoning_effort`, image, audio or file content parts, `tool` and `function` roles | `tools`, `tool_choice` (other than `none` or `auto`), `previous_response_id` (until the optional stateful stretch), `conversation`, `background`, `reasoning`, `include`, `text.format` other than text, `top_logprobs`, `prompt`, `max_tool_calls`, `context_management`, non-text content parts |
| Ignored | every field not listed, for forward compatibility | the same |

`model` is not matched against the loaded model (D-11): the response reports the served id, which comes from `--model-name` and defaults to the file name without `.gguf`. `GET /v1/models` returns that single model, `GET /v1/models/{id}` returns it or a 404, and `created` is the file's modification time.

**Logging.** One line per request: method, path, status, token counts, milliseconds. Prompts and completions are **never logged** unless `--log-bodies` is given.


### 7.12 Continuous batching (`Session/`, `Server/EngineLoop`, `CPU/CPUBatchModel`, `Metal/*+Batch`, `Shaders/Batch*.metal`) · extension, M13 · course: [P045], [P005], [P041]

The model is GPU-bound by weight reads: one decode step reads every weight matrix for one token's arithmetic, so a pass that serves several sequences for the same read is nearly free until compute or memory connects. M13 turns that observation into a batching contract, kernels, a continuous-batching scheduler and a server that uses it.

**The contract (`BatchBackend.swift`, D18).** A `BatchDecoderBackend` runs a list of `BatchItem(slot, token, position, wantsLogits)` in **one forward pass** and returns one logits row per item whose `wantsLogits` is true, in item order. The contract is that **a sequence's logits do not depend on what else is in the batch**. `BatchValidation.check` rejects an empty batch, more items than `maxBatchSize`, an out-of-range token or slot, a non-sequential position (inside a batch, the next item of a slot must continue that slot's cache), and a position past `capacity`, before any GPU or CPU work. A refused or failed batch leaves every slot as it was; `CPUBatchModel` rolls back the slots it touched, and the Metal model moves `MetalKVCache.lengths` only after its command buffer has completed. `wantsLogits` lets a prompt chunk skip the output head for all tokens but its last.

**Reference (`CPUBatchModel.swift`).** The oracle is deliberately simple: one `CPUModel` (and its one-slot KV cache) per slot, and the tokens of a batch run through their slot's single-token `step` in batch order (with `computeLogits: false` for tokens that want none). So the CPU batch path proves the scheduling and cache-slot rules and gives the tolerance oracle for the GPU; it cannot be faster than sequential execution, and `bench --batch --backend cpu` says so.

**Metal path (`MetalModel+Batch.swift`, `StepEncoder+Batch.swift`, `BatchScratch.swift`).** The whole batch is one command buffer. Every activation is a row-major matrix `[item][feature]`, one row per item; each kernel of a single-token step gets a `_batch` version in `Batch.metal` (embedding, RMSNorm, RoPE, KV append, attention, gather rows, router, combine) or `BatchGemv.metal` (dense GEMV and expert GEMV). The single-token kernels' arithmetic, thread counts and reduction order are copied exactly, so each row is **bit-identical** to the single-token step, not merely within tolerance. `gemv_*_batch` keeps a tile of vectors in registers: `GEMV_TILE` is function constant 0, built for 1, 2, 4 and 8 through `MetalContext.pipeline(_:constant:)`; the grid is `(ceil(rows / 4), ceil(batch / GEMV_TILE))`, so a batch of one runs the same cost as the single-token GEMV and a batch wider than 8 uses more threadgroups in y and re-reads the weights. A ragged last tile repeats the last vector's inputs for missing lanes and stores nothing for them. `BatchScratch` is allocated on the first `stepBatch` from `ScratchPlan` multiplied by `maxBatch`, so a single-sequence model pays nothing for batching. Dispatch count is `1 + 16·L + 3` (embedding, 16 per block, gather, final norm, head), independent of batch size; MoE does one router, one gate GEMV for all `batch·used` pairs, one up, one SwiGLU, one down and one combine per layer, not one dispatch per expert.

**KV cache slots (`KVLayout.swift`, `MetalKVCache.swift`).** The cache is `[slot][layer][kvHead][position][headDim]`, F32, with one length per slot. `slotStride = L · layerStride`; all offsets add `slot · slotStride`. Slot 0 is the single-token path's cache, so `step`, `length` and `truncate(to:)` are unchanged. Slots never read or write each other: `attention_batch` reads each item's own `(slot, position)` and only positions `0...position` of that slot; `kv_append_batch` writes each item's key and value into its slot, layer and position before attention runs.

**Scheduler (`BatchScheduler.swift`, D19).** One `step()` is one forward pass. (1) **Admit:** queued requests take free slots first come, first served; the free slot with the longest common prefix with the new prompt is chosen (the longest-idle slot if there is no prefix), only what follows that prefix is prefilled, and the prompt's last token is always run so logits exist. (2) **Compose:** every decoding sequence contributes one token first; the remaining budget goes to prefilling sequences in arrival order, at most `prefillChunk` tokens each. The budget is `min(maxBatchTokens, backend.maxBatchSize)` and must be at least `slotCount`, so a decoding sequence is never starved by a prefill. (3) **Run:** one `stepBatch`; if the whole batch fails, each sequence's span is retried alone, so only the sequence whose data fails ends with its error and the others finish as they would alone. (4) **Consume:** each sequence with logits samples with its own seeded sampler, ends on EOS, its token limit, a full slot or a callback returning false exactly where `GenerationSession` ends it, and otherwise queues the token for the next step. Each request's result reports its own `cachedTokens`, tokens, text, finish reason and counts.

**Engine thread and mailbox (`EngineLoop.swift`, `EngineHost.swift`).** The server has a thread per connection and one engine thread. A connection submits a request to the engine's inbox and waits on a `Ticket`; the engine thread runs the scheduler while there is work and pushes pieces and the final outcome to the ticket. A reader that stops early or throws cancels its ticket; because the engine can run ahead, `EngineHost` cuts the returned result at the token the reader consumed (re-decoding the kept tokens for `text` and `trailingText`), so the result equals `GenerationSession`'s for the same stop. A stuck reader blocks only its own connection thread; its unread tokens sit in its ticket bounded by its token limit. `EngineHost.deinit` stops the engine and releases the model before returning. `EngineStatistics` exposes submitted, steps, tokens, peak sequences/tokens and queue counts for tests and logs.

**Benchmarks (`bench --batch`, `BatchBenchReport.swift`).** The report times single-token `step` and `stepBatch` for B = 1, 2, 4, 8, 16 (or a caller's list) over different prompts, prints per-pass time, dispatches, GPU busy time, batch and per-sequence tokens/s, speedup and modeled bandwidth; checks that every generated token equals the solo run's; and times prefill of one prompt token by token against chunks of 4, 16 and 32, comparing the last token's logits bit for bit. Modeled bytes use `TrafficModel.bytesPerBatchStep`: non-expert weights once per tile of 8, each token's experts, and each sequence's KV context. Measured numbers are in the M13 result and `docs/guide/12-batching.md`.

**Limits, explicitly.** Slots reserve their full `--ctx` capacity (no paged KV); a server's KV cache is `slots × --ctx`. MoE expert GEMVs run per `(item, expert)` pair and do not group tokens by expert, so a batch of MoE tokens re-reads a shared expert's slab; `bench --batch` shows the smaller gain. The GEMV tile caps at 8 vectors and re-reads weights for wider batches; a real GEMM tile is future work (P005). The CPU batch path is sequential. `--slots` beyond `--batch-tokens` is refused as an invalid configuration. The server's scheduler queue has no `--max-waiting` 503; connections are bounded at 64.

### 7.13 Streaming REPL (`Session/ReplReport.swift`, `Session/ChatSession.swift`) · extension, M14 · course: [P037], [P040], [P044]

M6's `chat` is a pipeline REPL: one line in, one complete reply out, a transcript report on standard error. M14 adds the interactive counterpart, `swiftinfer repl`, in the spirit of `ollama run`: the model is loaded once from the command line, the user types messages, and every piece of the reply is written as soon as the model produces it.

**Streaming.** `GenerationSession.generate` already calls its token callback for every sampled token with the text that token completed, before the next model step runs. `ChatConversation.respond` gains an `onText` callback (default: accept every token and buffer, as `chat` does) and `runRepl` forwards each non-empty piece to standard output immediately and the session's `trailingText` after the last token. The resulting text is exactly the buffered reply; the guide's sample and the `ReplTests` suite assert that pieces plus trailing text equal it and that every piece is emitted before the per-turn report. Prefix reuse still applies across turns because the conversation appends the reply as text, so a second turn only prefills the new suffix.

**Input and commands.** Each line outside a multiline block is a user message. A line of `"""` opens multiline mode; lines are collected verbatim (blank lines and indentation included) until a line of `"""` closes it, and the block is sent as one message. A line beginning with `/` is a command and is never sent to the model:

| Command | Effect |
| --- | --- |
| `/help` (or `/?`) | list the commands and the settings keys |
| `/show` | current settings, context size, cache flag, backend and preset; the system message if one was set |
| `/set KEY VALUE` | change `temperature` (or `temp`), `top-k`, `top-p`, `seed` or `max-tokens`; `0` or `off`/`none` switches top-k/top-p off; an invalid value is reported and changes nothing |
| `/clear` (or `/reset`) | forget the conversation and the cache; a `--system` message is kept |
| `/bye` (or `/exit`, `/quit`) | leave the REPL |

An unknown `/` line is reported and ignored. A blank line outside multiline mode is ignored.

**Terminals and pipes.** Standard output carries only the assistant's streamed text, so `printf '...\n/bye\n' | swiftinfer repl FILE > reply.txt` is a filter, exactly like `chat`. The model header, the `>>> ` and `... ` prompts, the per-turn statistics line (prompt tokens, reused and prefilled, first-token time, prefill/decode times and finish reason), command output and errors go to standard error. The CLI passes the prompts only when standard input is a terminal (`isatty`), so piped input produces no markers at all. `--system TEXT` seeds a system message; the preset is inferred from the architecture or chosen with `--preset`, and the backend and context flags match `chat` (including `--no-kv-cache`).

---

## 8. Verification strategy

| Layer | What | Oracle | Pass rule |
| --- | --- | --- | --- |
| 1. Parser | Synthetic GGUF round trip; **corruption matrix** (bad magic and version, overflowing counts, truncation at every byte (the whole sample file, and the first 4 KiB of a real file), a sweep that changes every header byte, overlap, misalignment, duplicate names) | Our test-support GGUF **writer** | Every case is a typed error; no trap; every `GGUFError` case is reached by some file |
| 1b. Known answers | The three pinned files in Appendix A | Values from section 4.2 | Exact match, including `dataStart + lastEnd == fileSize` |
| 1c. Large offsets | Synthetic **sparse** GGUF with a tensor above 4 GiB | Hand-computed | Correct read on the CPU (M1) and on the GPU (M5, once the weight store exists). Guards 32-bit offset bugs. **As built (M5), the GPU half:** a tensor that starts exactly 4 GiB after a decoy of the same shape reads at its true address, and a sparse table of 2,100,000 rows of 2,048 Q8_0 weights (4.57 GB) whose row 2,050,000 is the only one that is not a hole is found by both `embed_row_q8_0` and `gemv_q8_0`; a kernel that kept 32 bits of the address would read zeros. A 32-bit row offset planted in each of the two kernels was caught by this test and by no other |
| 2. Formats | Byte-exact fixtures per type (C3, C4, later C5); round trips against the stated bounds; fused against staged; real-file checks (SmolLM2 Q8_0 identity, OLMoE Q4_0 against Q8_0) | Hand-derived bytes; Double reference decoders and llama.cpp's quantizers re-written in the test target | Exact bytes; every element inside its bound; a real file re-quantizes to its own bytes |
| 3. Tokenizer | 147 strings per model as committed **golden vectors** (87 written by hand: ASCII and code, contractions, digits, leading, trailing and repeated spaces, newlines, tabs, accents, combining marks, CJK, emoji and sequences, special tokens; 60 seeded random), each with special tokens parsed and not; the course's toy vocabulary (P037) with its exact IDs; 600 random Unicode texts, special-token texts and 8 very long texts per model against the **live** oracle; an opt-in sweep of every Unicode scalar in five contexts; llama.cpp's letter and number table against Swift's for every scalar; properties (round trip, streaming equals whole decoding, merge loop equals a rescanning reference) | **`llama-tokenize`** (golden IDs, and live), the table in llama.cpp's `unicode-data.cpp`, a rescanning reference BPE | IDs identical; `decode(encode(s)) == s` byte for byte; a difference outside the recorded known limitation fails |
| 3b. Chat prompts | Three conversations per model (one user message; system and user; system, user, assistant, user), rendered by the models' own `tokenizer.chat_template` | **jinja2 3.1.6** with `trim_blocks` and `lstrip_blocks`, and `llama-tokenize`; committed as `chat-goldens.json`, so the tests need neither | Prompt strings identical byte for byte; IDs identical. **As built (M6):** all six prompts and all their token IDs match, and the run found that OLMoE's role markers are ordinary text, not special tokens |
| 4. Kernels | Each Metal kernel vs its CPU function on random and real-weight slices | CPU oracle | Calibrated per kernel (start at abs 4e-5 + rel 8e-5 as in [P035]); report cosine and max error ([P034]). **As built (M5):** `swiftinfer check` runs 29 checks through the same `StepEncoder` methods the model uses, on random data (weights are random bytes in the file's format, so both sides decode the same bytes), at SmolLM2's shapes and at ragged ones. Worst error 4.77e-7; the worst use of the allowance is 0.010 (`gemv_q8_0`, 49,152 rows by 576 columns). The allowance was **kept** at the standard 4e-5 + 8e-5, and the unit tests hold the kernels to a tenth of it. Real-weight slices were not used: the real model is covered by layer 5. **As built (M13):** 84 checks: the 40 single-token checks plus 44 batch checks on batch sizes 1, 2, 3, 5, 8, 9 and 17 (each GEMV tile, ragged tiles, more than one tile), all formats, ragged rows and columns, both KV layouts and MoE expert pairs. `MetalBatchKernelTests` additionally compares each batch kernel row by row with the single-token kernel using `==` |
| 4b. Kernel validation | The layer 4 tests again under Metal API and shader validation, with a deliberate out-of-bounds twin per kernel family (7.8) | Metal validation, which reports through its output only (4.1a) | No `[GPUDebug]` line for the real kernels; the twins **must** produce one. **As built (M5):** `scripts/test.sh --validate` and `scripts/check-validation-log.sh` (7.8); 11 twins; the gate also fails when a twin is not reported. **As built (M13):** 19 twins (new batch twins include ragged GEMV tiles, batched attention, gather, router and expert batch) and 22 reports, none from a real kernel; `scripts/test.sh` requires all 19 |
| 4c. Shader lint | The shader source compiled offline with all warnings as errors | `xcrun metal` (optional; needs the Metal Toolchain) | Clean, or skipped with a visible message. **As built (M5):** `scripts/check-shaders.sh`, with a self-test. **As built (M13):** 52 kernels / 1,575 lines, including `Batch.metal` and `BatchGemv.metal` with the `GEMV_TILE` function constant |
| 5. Model, CPU vs Metal | Named captures for every layer | CPU oracle | Within calibrated tolerance; **first-divergence report** ([P042]). **As built (M5):** 273 captures per position for SmolLM2 (7.5), compared in order against the CPU model, with the tolerance `1e-4 + 2e-4 · |reference| + 2e-5 · (the largest |reference| of the vector)`; the first capture out of tolerance is reported with its position, element and ratio. Measured (release build): 1,092 captures of 4 positions, the closest at 0.056 of the allowance; 24,570 captures of 90 positions, the closest at 0.088 |
| 6. KV cache | Cached logits vs full recompute at several positions; cache growth; overflow and rollback errors; prefix reuse; the ablation. **As built (M4):** 14 tiny models (F32, F16, Q8_0 and Q4_0 weights, MHA, MQA and GQA, tied and untied head, partial rotary, a non-square head, odd epsilon and base), each against a Double reference that never touches the cache and attends over the whole prefix with a causal mask; and SmolLM2 against the same reference reading the real file | Full-prefix recompute ([P040]); `ReferenceTransformer` in the test target | Within 1e-4 at every position (measured: 1.6e-6 on the tiny models, 1.05e-5 on SmolLM2); counts exact. **As built (M6):** a warm prefill is bit-identical to a cold one on CPU and Metal tiny models, a repeated request prefills only its last prompt token, the no-cache run selects the same tokens and its modeled reads are triangular, and `bench --ablation` prints the O(T) against O(T²) table. Overflow and rollback stay covered on both backends from M4 and M5. **As built (M13):** slots are disjoint runs of the same layout in both orders, the budget is `S` times one slot's, truncating one slot leaves the others, and a reused or cut slot leaks nothing |
| 7. MoE | Hand-computed 2-expert and 4-expert cases; routing invariants (k distinct ids; weights sum to 1 when renormalized; lowest-index tie-break); CPU vs Metal ids and weights. **As built (M9):** the standard suite is 40 checks (the Q4_0 embedding, the Q4_0 and Q6_K GEMVs, and a Q4_0 expert slab); Q6_K has a hand-built block fixture; the Q4_0 OLMoE file runs on both backends and selects the same 16 tokens; the validation gate still has 14 twins because the new GEMV/embedding kernels are siblings of the Q8_0 ones with the same guard. **As built (M8, Metal):** the router's ids are exactly the CPU's and its weights within 1e-5 in every capture of three tiny models; 32 greedy tokens agree on tiny models and on OLMoE Q8_0. **As built (M7, CPU):** routing by hand (including a four-way tie and a NaN), three tiny olmoe models against the independent Double reference (QK-norm, NEOX, router, expert slabs; worst logit difference under 1e-4), the expert slabs against the whole tensor (every byte covered once), metadata refusals, and the Metal refusal | Hand values; CPU oracle | Ids **exact**; weights within 1e-5. **As built (M7):** the top-k ids are exactly the probabilities' order, ties to the lower id; the weights are the unnormalized probabilities, so they do not sum to 1 for olmoe |
| 8. External | 3 to 5 prompts per model: top-5 logits at the last prompt position and a 32-token greedy continuation. **As built (M7, OLMoE Q8_0):** two prompts, the ten largest logits at the last position, the measured F16-cache noise floor, and the first 8 greedy tokens; the top three logits agree in order and the eight tokens agree exactly, while ranks 4 to 10 differ only where llama.cpp differs from itself | **As built (M4, SmolLM2):** 4 prompts (three of 32 tokens, one chat turn that ends in EOS after 7 tokens), the five likeliest tokens at every one of 104 steps, and the ten largest raw logits at the last prompt position, with llama.cpp's own noise floor stored beside them (4.1b) | **llama.cpp**, stored as small golden JSON (`generation-goldens.json`) | Teacher-forced top-1 agreement at every step, or a near tie for both engines; candidate gaps within the noise floor; raw logits within 1.25 times the noise floor; the free greedy run equals the golden one, or its first difference is a flagged near tie |
| 9. Smoke | `generate` produces coherent text; `bench` report prints parity status; `chat` holds a two-turn conversation; `repl` streams replies and handles commands. **As built (M14):** the streaming callback receives one piece per generated token, the pieces plus trailing text equal the buffered reply, every piece is emitted before the turn report, `/set` validates and updates the settings, `/clear` keeps a `--system` message, `"""` multiline input becomes one message, and piped input writes only replies to stdout | Human reading; the transcript itself | n/a. **As built (M6):** a two-turn chat on SmolLM2 answers both turns coherently, and its report shows 60 of 76 prompt tokens reused on the second turn. **As built (M5):** the `bench` report ends with a parity row (the first prompt tokens against the CPU model, every capture), and prints FAIL with the first divergence when it does not hold |
| 10. Server wire | **HTTP parser:** valid requests fed whole and fed one byte at a time give identical results; malformed ones (no CRLF, oversized header, bad or duplicate `Content-Length`, `Transfer-Encoding`, bare LF) are typed errors. **Shapes:** every response and event type encodes all fields the spec requires, with nulls written explicitly (W2, W3, W6, W7); SSE framing; contiguous `sequence_number`. | Required-field lists transcribed from the OpenAPI spec (Appendix C) | Exact |
| 10b. Server behavior | Streamed deltas concatenated equal the non-streamed text (temperature 0 and a fixed seed); a `stop` string never appears in the output and never splits across events (property test with random token boundaries and multi-byte text); a warm prefix-reuse run equals a cold run and reports `cached_tokens`; a fully cached prompt still returns logits; a client that disconnects mid-stream frees the engine within one token; a slow-header client times out. **As built (M13):** four concurrent requests over three slots (one waits) each get the exact reply they get alone; a `stop` string cuts the token count and reports `finish_reason: "stop"`; the engine host's own tests cover batches shared by callers, early stop while the engine ran ahead, a failing request isolated from its neighbours, and shutdown. | Our own non-streamed path; a cold run; a single-slot server | Text exact; counts exact; each request equals the solo session |
| 10c. Real clients | Optional and dev-only: the official `openai` Python SDK from `scripts/sdk-smoke/` (`chat.completions` and `responses`, streaming or not, `models.list`, one rejected parameter); `curl` transcripts; the same requests against `llama-server`, diffing **shapes** (keys, event order) and never text. | openai-python; llama-server (D-2) | No client exception; shapes equal, differences listed |
| 11. Batching | The batch contract against the single-token oracle: every row of every batch equals the solo logits bit for bit on the GPU and bit for bit on the CPU; decode batches, prefill chunks and mixed batches of several shapes; a prompt prefilled in chunks of 1, 2, 3, 5, 8 and 16 then decoded; batch checks on SmolLM2 Q8_0 and OLMoE Q8_0 and Q4_0; scheduler runs against `GenerationSession` with random arrivals, slots, budgets, chunks, sampling, cancellations and failures; mailbox concurrency and early-stop cuts; `bench --batch` parity rows. | Single-token `step`/`CPUBatchModel`/`GenerationSession`; an independent reference where one exists | Exact tokens, text, finish reason and counts; row equality with `==` on the GPU, within 1e-4 against the CPU oracle; refusal rollback; one command buffer and fixed dispatch count |

**Parity is rank- and tolerance-based, not bit-exact** (C11).

**Toolchains.** The whole suite runs on both supported toolchains before each milestone commit (D15). A test that needs an Xcode-only tool, or a model file, skips with a visible message when it is absent.

**Test data policy.** No weights in git. Tests that need a real model read `SWIFTINFER_MODELS`; if a file is absent the test is **skipped with a visible message**, never silently passed. `scripts/fetch-models.sh` (`list`, `get`, `headers`) puts the files in `models/` or `$SWIFTINFER_MODELS`; header-only copies in `models/headers/` serve the M1 known answers only. `scripts/test.sh` repeats the skip count at the end. Golden JSON is small and committed. Golden files require a reference run: llama.cpp 1.1.1 is installed here as a dev-only tool (decision D-2, section 4.1b). Tests that call it skip with a visible message when it is absent, and the committed golden JSON needs neither it nor Python.

---

## 9. Milestones

Sizes are relative: **S** small, **M** medium, **L** large, **XL** very large.

```mermaid
flowchart LR
  M0 --> M1 --> M2 --> M3 --> M4
  M4 --> M5
  M4 --> M6
  M4 --> M7
  M5 --> M6
  M5 --> M8
  M7 --> M8
  M8 --> M9 --> M10
  M6 --> M10
  M6 --> M11 --> M12 --> M13
  M8 -.-> M11
```

Each milestone is a **vertical slice**: after M4 you have a working CPU engine, after M5 a GPU dense engine, after M8 a GPU MoE engine. The project is useful if stopped at any of those points. M11 to M13 are extensions: M11 needs only M6, and the dotted edge means "scheduled after M8" so that the original request is met first; it can be pulled forward without touching any other milestone.

### M0 · Skeleton and toolchain (S)
- **Build:** `Package.swift` (6.2, macOS 15, no dependencies); targets as in 6.1; `.gitignore`; `scripts/test.sh`; `swiftinfer metal-info`, which productizes the throwaway probe (device limits, runtime compile, bandwidth, dispatch cost).
- **Exit:** `swift build` is clean. `scripts/test.sh` is green with one GPU test. `metal-info` reports figures consistent with 4.1 (bandwidth ≥ 300 GB/s, dispatch cost under 5 µs). The import allow-list check fails on a deliberate `import Accelerate`.
- **Course:** [P000], [P001], [P006].
- **Result (2026-12-09), every exit criterion met:** `swift build` succeeds, with only the three known Command Line Tools linker warnings (4.1). `scripts/test.sh` runs the checker's self-test, the import check and 8 GPU tests, all green. `metal-info` (release build, seven invocations, one of them `--quick`): device limits identical to 4.1; bandwidth best 349 to 358 GB/s over the six 1 GiB runs (344 for the 128 MiB `--quick` run); dispatch cost 1.1 to 2.3 µs GPU and 1.3 to 2.5 µs wall; shader compile 443 ms for the first process, 43 ms for unseen text, 1 ms cached. A deliberate `import Accelerate` in `Sources/SwiftInfer` makes the checker exit with status 1. Guide: [`docs/guide/00-skeleton-and-toolchain.md`](../guide/00-skeleton-and-toolchain.md).
- **Deviation:** shaders live in `Sources/SwiftInfer/Shaders/`, not in `Metal/`. The course keeps `.metal` files alone in the copied folder, whereas the layout sketched here mixed Swift and `.metal` files in one `.copy` directory, which nothing had tested.
- **A test caught a weak test:** the first bandwidth fill XORed to zero over the whole buffer, which would have let a kernel that read nothing pass. The fill now returns its XOR and guarantees it is non-zero.

### M1 · GGUF reader and `inspect` (M)
- **Build:** `MappedFile`, `ByteReader`, `GGUFFile`, validation (7.1), the test-support GGUF **writer**, `inspect`.
- **Exit:** the three Appendix A files reproduce every 4.2 value exactly. The corruption matrix passes. The sparse above-4 GiB fixture reads correctly.
- **Course:** [P036], [P002].
- **Watch out:** metadata arrays hold about 100,000 strings; measure parse time and parse lazily if it is slow.
- **Result (2026-12-09), every exit criterion met:** the three Appendix A files reproduce every section 4.2 value exactly (SmolLM2 Q8_0 from the full file; the two OLMoE files from header-only sparse copies of the true size, for which `dataStart + last tensor end == file size` holds against the real size). 35 tests pass: a hand-assembled 352-byte file, 52 corruption cases that together reach every `GGUFError` case, truncation at every byte, a sweep that changes every header byte, a sparse tensor above 4 GiB with a decoy 4 GiB earlier, and the known answers. Five bugs planted on purpose in the parser (a 32-bit offset, no overlap check, no range check, any byte as a boolean, no alignment padding) were each caught; the missing range check crashed the test process instead of failing it, because the range check also guards the `Int` conversion after it. Metadata parse time, release build, 8 runs each: 9.4 to 9.6 ms for SmolLM2 (two outliers near 20 ms) and 8.5 to 9.1 ms for the OLMoE headers (outliers up to 10.6 ms), over about 147,000 and 150,000 array elements, so eager parsing stays and the lazy fallback is not needed. Guide: [`docs/guide/01-gguf-reader.md`](../guide/01-gguf-reader.md).
- **Deviations:** (1) `GGMLType` (ids, block size, bytes per block, `rowByteCount`) moved from M2 to M1, because a tensor's byte count and the "is the file long enough" check need it. It lives in `Formats/GGMLType.swift`; M2 adds decoding and dot products. (2) The GPU half of layer 1c (a Metal buffer bound to the mapping at an offset above 4 GiB) moved to M5, where the weight store exists. (3) New: `scripts/fetch-models.sh` with a `headers` mode, and `scripts/test.sh` now fails when a `--filter` matches no tests (`swift test` exits 0 in that case). (4) New header facts, now in section 4.2: the OLMoE files have no `rope.dimension_count`, and the Q4_0 file has 38 keys with its directory ending at byte 1,782,235.

### M2 · Tensor formats and CPU dequantization (M)
- **Build:** F16, BF16, Q8_0, Q4_0 decoding and `dot`; byte-exact fixtures; error metrics. (`GGMLType` has existed since M1.)
- **Exit:** every fixture passes; Q8_0 round-trip error is bounded per element by `d/2 + 127·|d − d16|`, which is half a quantization step plus the cost of storing the scale in fp16 (Deviations, 1); Q4_0 nibble order is proven by a fixture that would fail with adjacent-pair packing (C4).
- **Course:** [P029] to [P034].
- **Result (2026-12-09), every exit criterion met:** 86 tests in 11 suites pass (43 in 6 before M2). Hand-derived byte-exact fixtures cover F32, F16 (subnormals, the largest finite half, infinities, −0, NaN), BF16, a Q8_0 block and a two-block dot (124 and 6060), and a Q4_0 block, a negative scale and a two-block dot (48 and 2792); the Q4_0 fixture decodes differently from the course's adjacent-pair layout at 30 of 32 weights, so it can tell the layouts apart. Round trips of 8,192 heavy-tailed weights at four weight scales stay inside the bounds of Deviation 1, and the largest error reaches 0.45 steps, so the bounds are not vacuous. Fused and staged dot products agree for all five formats. On real files `[local]`: every Q8_0 block of the SmolLM2 file (211 tensors, 204,672 rows, 4,202,496 blocks) decodes like an independent decoder and re-quantizes, with a transliteration of llama.cpp's quantizer, to the file's own bytes (72.6 s in a debug build with `SWIFTINFER_EXHAUSTIVE=1`; the default run samples 2,743 rows in about 1 s). For the 126 non-zero rows among the first 128 embedding rows of the two OLMoE files, the Q4_0 row and the Q8_0 row of the same token have cosine 0.9931 on average (lowest 0.9872, largest RMSE 0.0009) under the real layout, and an average |cosine| of 0.067 (highest 0.163) under adjacent pairs. 23 bugs planted on purpose in the decoders, the metrics, the row addressing and `inspect` were each caught: 21 by a named test failure and 2 (an unchecked output size, a row address one row late) by a crash. The full suite also passes, 86 tests, under both toolchains installed on the machine (Command Line Tools, Swift 6.4, and Xcode 27.2, Swift 6.4.2), with the library and the tests built with warnings as errors. Guide: [`docs/guide/02-tensor-formats.md`](../guide/02-tensor-formats.md).
- **Deviations:** (1) The Q8_0 exit criterion as first written, "half a quantization step", is false in general. The quantizer divides by the exact scale `d` but the file stores `d16`, `d` rounded to fp16, and the decoder multiplies by `d16`, so an element can be off by up to `d/2 + 127·|d − d16|`. A test builds a block with `d = 1.0003`, stored as 1.0, in which one element is off by 0.528 against half a step of 0.500. The Q4_0 bound is `|d|/2 + 8·|d − d16|`, or `|d| + 8·|d − d16|` for the clamped element opposite the block's extreme. (2) Course erratum: P034's worked example calls index 1 the argmax of `[1, 1]`, which contradicts its own first-maximum rule (that gives index 0); with `a = [1, 2]` and `b = [1, 1]`, argmax agreement is false. The test follows the rule. (3) `ErrorMetrics` goes beyond the course: any NaN makes the numeric metrics NaN and `argmaxAgrees` false, and a NaN is never the argmax. (4) New facts from real data: rows 0 and 126 of OLMoE's `token_embd.weight` are exactly zero in both files, and a zero Q4_0 block is stored with scale −0 (`0x8000`) and nibbles 8, because the scale is `max / −8`. (5) `inspect` warns about tensors whose format has no CPU decoder (the OLMoE Q4_0 file: `output.weight`, Q6_K); a test records that this is the only gap, to be updated at M9. (6) `GGUFFile` gained `withRow`, `dequantizeRow` and `dot(row:of:with:)`, and the test target gained `QuantReference` (llama.cpp's quantizers and a second set of decoders) and a full-file check of the model path (`ModelFiles.fullURL`).
- **Found while testing:** the array form of `dequantize(row:columns:)` allocated its output from `columns` before validating it, so a negative count crashed instead of throwing; the first run of the OLMoE layout test failed because two zero rows count as a perfect cosine of 1 for the wrong layout; the first mutation run showed that no test refused a row longer than expected; and `ErrorMetrics` gave a cosine of 0 for a NaN against an all-zero vector, because the zero-vector rule was checked before the NaN rule (found by reading the code; the new assertion was shown to fail without the fix).

### M3 · Tokenizer (L)
- **Build:** BPE from GGUF, byte-to-unicode map, `olmo` and `smollm` pre-tokenizers, special tokens, streaming decoder, `tokenize`.
- **Exit:** all golden vectors for both models match exactly. Random-Unicode round trip passes. Any pre-tokenizer difference found against llama.cpp is either fixed or recorded as a known limitation with an example.
- **Course:** [P037].
- **Gate:** a golden mismatch blocks M4 (risk R1).
- **Result (2026-12-09), every exit criterion met:** 207 tests in 24 suites pass (86 in 11 before M3); 121 tests in 13 suites are the tokenizer's and take about 13 seconds of test time in a debug build. All 147 golden texts per model (87 written by hand, 60 seeded random) give llama.cpp's IDs, with special tokens parsed and not, and every one round-trips byte for byte; the course's toy vocabulary (P037) reproduces its worked example state by state. Against the live `llama-tokenize` (build 12977), 600 random Unicode texts, 19 special-token texts in both parse modes and 8 texts of 20,000 to 225,000 characters per model agree. With `SWIFTINFER_EXHAUSTIVE=1`, each of the 1,112,064 Unicode scalars, alone and in four contexts (5,560,320 texts per model), gives llama.cpp's IDs for both models: 0 differences, in 142 s and 149 s on the final code. Comparing llama.cpp's own class table with Swift's for every scalar found the one pre-tokenizer difference, which is recorded as a known limitation with an example (7.3): Swift's Unicode data is 17.0 and the table is 15.1, 9,039 scalars differ, and of 198,858 probe texts per model 93 give other IDs for SmolLM2 and none for OLMoE. 63 bugs planted on purpose in the byte map, the pre-tokenizer, the merge table and loop, the special-token search, the encoder, the decoders and the vocabulary loader were each caught by a named test failure (1 to 56 failing tests, median 5; none needed a crash or a timeout, and none is caught only by a test that needs llama.cpp). The first run, of 61 bugs, left two alive (see Found while testing), and the tests that now kill them are new. The full suite also passes under both toolchains installed on the machine (Command Line Tools, Swift 6.4, and Xcode 27.2, Swift 6.4.2), with the library and the tests built with warnings as errors; the Command Line Tools build prints the five known linker warnings (4.1a). Guide: [`docs/guide/03-tokenizer.md`](../guide/03-tokenizer.md).
- **Deviations:** (1) The plan's assumption `[assumed]` that `parseSpecial: false` switches the whole special-token step off was wrong: llama.cpp skips only control and unknown tokens and still matches user-defined ones, as its source and its binary both show. 7.3 and C14 say so now. (2) The pre-tokenizer is a hand-written scanner over scalars, not `NSRegularExpression` (7.3 gives the reasons). Its classes come from the standard library, which is why the known limitation exists. (3) New, from the files: SmolLM2's vocabulary has no token for 21 byte values and OLMoE's for 13, so `MissingBytePolicy` exists, with `.error` as the default and llama.cpp's `.skip` available. (4) Only the names `olmo` and `smollm` are accepted for `tokenizer.ggml.pre`; `gpt-2`, which the plan listed beside `olmo`, is refused, because no file here could check it. (5) The CLI is `tokenize FILE TEXT [--ids] [--no-parse-special] [--no-bos] [--skip-missing-bytes] [--stdin]` and `tokenize FILE --info`, not `[--special]` (7.10). (6) Deliberate differences from llama.cpp, listed in the guide: a duplicate token text and a malformed merge line are typed errors; a normal token with a character that is not a byte stand-in decodes to its UTF-8; spaces are not cleaned up after decoding; there is no lstrip or rstrip; among special tokens of equal length the lower ID goes first. (7) llama.cpp 1.1.1 was installed, which settles D-2 and closes R4 (4.1b).
- **Found while testing:** the special-token assumption was found by reading llama.cpp's source and confirmed with `--no-parse-special`. The exhaustive sweep passed for all 5,560,320 texts per model while a real difference existed, because none of its five contexts had the right shape; the difference came out of the comparison of class tables and a probe of the 9,039 differing scalars in 22 contexts. `String.contains` compares Characters, so a filter for `<|endoftext|>` let a text through when a combining mark followed it, which broke a batched oracle call; the filter, and the oracle's precondition, now compare bytes. The first run of the planted bugs left two alive, U+0800 counted as two bytes and U+10000 as three, because no test held those scalars; two tests now cover the byte length of every scalar.

### M4 · Dense model on CPU: KV cache, sampling, `generate` (L)
- **Build:** `ModelConfig`, `ArchSpec` (`llama`), weight binding, `CPUModel.step`, `CPUKVCache`, `Sampler`, `GenerationSession`, `generate --backend cpu`.
- **Exit (SmolLM2 Q8_0):** a 32-token greedy continuation matches the golden one for 3 prompts, or the first divergence is explained by a near tie. Cached equals full-recompute logits within 1e-4. Text is coherent. Tied head works (C9).
- **Course:** [P013], [P015], [P016], [P018], [P022], [P023], [P035], [P038] to [P040].
- **Expectation:** single-digit tokens per second on CPU; it is an oracle.
- **Result (2026-12-10), every exit criterion met:** 357 tests in 35 suites pass (207 in 24 before M4); 150 tests in 11 suites are M4's, and a full run takes 25 to 32 seconds of test time in a debug build (the library is built with `-O`, D17). **SmolLM2 Q8_0 on the CPU runs at about 31 tokens per second** in decode (release build, M2 Max; the plan expected single digits), with 45 KiB of cache per position. *Greedy continuations:* for all three 32-token prompts the free greedy run equals llama.cpp's token for token (zero disagreements in 96 steps), and the chat turn equals it for its 7 tokens and then sits on a near tie (llama.cpp puts EOS ahead by 0.081, this engine puts token 657 ahead by 0.057). Teacher-forced, the top choice agrees at 103 of the 104 steps, and the one that does not is that near tie; the distance from the leader to the other four candidates agrees within 1.0 at every step (worst measured 0.58) and within 0.35 on average (measured 0.10 to 0.15); the ten largest raw logits at the last prompt position are within 1.25 times llama.cpp's own noise floor (worst measured 0.95 against floors of 0.76 to 1.07). *Cached against full recompute:* 14 tiny models (F32, F16, Q8_0 and Q4_0 weights; MHA, MQA and GQA; tied and untied head; partial rotary; a non-square head; an odd epsilon and base) and SmolLM2 itself agree with an independent Double reference at every position within 1e-4: **worst 1.6e-6 on the tiny models, 1.05e-5 on SmolLM2** (10 positions of 49,152 logits). A fresh recompute is bit-identical to the cached run, and a rollback reproduces its logits exactly. *Tied head (C9):* SmolLM2 has no `output.weight`, and a test shows that a tied model gives, bit for bit, the logits of a model whose separate head is a copy of the embedding. *Text:* greedy text is fluent and, as greedy text of a 135 M model is, repetitive; a seeded sample is repeatable. 131 bugs planted on purpose in the kernels, the cache, the model step, the weight and configuration checks, the sampler, the session and the command were each shown to the M4 test set: **125 are caught by a named test failure, 5 only by a crash of the test process, and 1 is an equivalent bug** that no test can tell from the original (the first run, of 103 bugs, left five alive and a second batch of 26 left six; see the guide). The full suite also passes under both toolchains installed on the machine (Command Line Tools, Swift 6.4: 357 tests in 26 s with the five known linker warnings; Xcode 27.2, Swift 6.4.2: 357 tests in 32 s), with the library and the tests built with warnings as errors. Guide: [`docs/guide/04-dense-model-on-cpu.md`](../guide/04-dense-model-on-cpu.md).
- **Deviations:** (1) **The CPU kernels sum in Double** (D16), not Float32 as 7.5 first said, so that the oracle is more accurate than what is compared with it. (2) **Debug builds of the library are optimized** (D17): unoptimized, a SmolLM2 step took 2.35 to 2.6 s. (3) Speed: 31 tokens per second where single digits were expected; nothing was tuned. (4) **Four golden prompts, not three**, the fourth a chat turn that ends in EOS, and the comparison with llama.cpp is by rank and by gap against a measured noise floor, not "logits within a calibrated tolerance" alone: llama.cpp differs from itself by up to 1.07 logits across its own configurations (4.1b, R3). (5) The loaders are stricter than the plan: a key that would change the output and that the engine does not implement is a typed error, a transposed matrix is refused even when it is square, and **every tensor of the file must be used** (7.4). (6) **Only the model's own EOS ID ends a generation**; llama.cpp ends on a longer list of end-of-generation tokens, which M6's chat loop may need to match (7.9). (7) `DecoderBackend` gained `vocabularySize`, `capacity` and `cachedLength`, and `truncateCache` can throw (7.5). (8) **Named captures** were not built: they arrive with the per-layer comparison of M5 (7.5). (9) Verification layer 6's oracle is `ReferenceTransformer`, a Double model written for the tests that shares no code with the library, and layer 8's is the committed `generation-goldens.json` (section 8). (10) `ModelWeights` has an `internal` initializer that takes already-checked parts, used by one test to build a model with a deliberate fault. It is library code written for a test, which is why it is not `public` and says so in its comment. (11) `generate`'s report lists top-k and top-p when they are set (it first left them out, see below).
- **Found while testing:** llama.cpp's noise floor, which no tolerance could have guessed and which the plan's "calibrate at M4" turned into a measurement (4.1b). **A bug that no logit can show:** rotating every query and key one position too far leaves every score, and so every logit, unchanged, because attention depends only on the distance between positions, yet the cache holds keys after RoPE and M6's prefix reuse will mix entries from different runs; the first planted-bug run found it alive and a test now checks the cache itself. A debug build 70 times too slow (D17). `llama-tokenize` dying with SIGBUS under overlapping launches (4.1b). And the planted bugs themselves: the first run left five alive (two length checks that had been tested in one direction only, and three behaviors that no test looked at: the position given to RoPE, which no logit shows, the boundaries of the sampler's draw, and the text a stream still holds back at the end), the second batch left six, of which three were checks that a later check covered by accident, so that "some error" passed (the tests now compare the whole error and use an overflow that wraps around to a believable number), one was an untested repair path that no valid file can reach, and one was equivalent. **The report of the sampled run left out `--top-k`; no planted bug had found it, reading the guide's own sample output did**, because the test of the report passed top-k and top-p and asserted only the temperature and the seed.

### M5 · Metal dense backend (XL)
- **Build:** `MetalContext`, `WeightStore`, `ScratchPlan`, the kernels in the 7.8 catalogue except MoE, `MetalModel`, `check`, capture mode, `--backend metal`. With Xcode available (4.1a): the optional shader lint and the validation gate (7.8).
- **Exit:** every kernel passes parity. Per-layer captures match the CPU oracle for all 30 layers. Greedy tokens equal the CPU's for 64 steps. **One command buffer per token** is confirmed by a counter. Throughput is **measured** and reported against the section 10 ceiling. The kernel tests pass under Metal validation with no `[GPUDebug]` output, and the deliberate out-of-bounds twin of each kernel family makes the gate fail (layer 4b).
- **Course:** [P004], [P009], [P010], [P015], [P023], [P041], [P042].
- **Result (2026-12-10), every exit criterion met:** 439 tests in 42 suites pass (357 in 35 before M5); 82 tests in 7 suites are M5's, and a full run takes 24 to 32 seconds of test time depending on the toolchain. *Kernels:* `swiftinfer check` runs 29 checks on random data through the same `StepEncoder` methods the model uses, at SmolLM2's shapes and at ragged ones, and all pass with a tenth of the allowance `4e-5 + 8e-5 · |expected|`; the worst measured error is 4.77e-7 and the worst use of the standard allowance is 0.010 (`gemv_q8_0`, 49,152 rows by 576 columns). *Captures:* both models hand out 273 named intermediates per token (3 + 9 per layer) in the order they compute them; the first out of tolerance is reported with its position, element and ratio. Against the CPU oracle, 1,092 captures of 4 positions pass with the closest at 0.056 of the allowance, and 24,570 captures of 90 positions pass with the closest at 0.088 (largest absolute error 9.82e-5). *Tokens:* for all four golden prompts, 64 greedy tokens from the Metal model are the CPU model's tokens and the text is equal; the CPU model is itself llama.cpp's from M4. *One command buffer per token:* a counter on `MetalContext` proves exactly one is committed per token fed, at the start of a run and deep into it, and none for a refused token; a step is **483 dispatches**, counted, against the plan's estimate of about 425, and the fast and capture paths give the same logits bit for bit. *Throughput (release build, M2 Max, machine not idle, `swiftinfer bench`):* **250 to 290 tokens per second** in decode against 30.3 on the CPU model, which is about 42 to 44 GB/s of modeled weight traffic against a streaming-read probe of 369 to 374 GB/s. The section 10 hypothesis of at least 300 tokens per second **is falsified**; the measured rate is about a tenth of the 2,524 to 2,558 tok/s ceiling, and `bench` prints both. *Validation:* `scripts/test.sh --validate` runs 83 Metal tests under API and shader validation, and the gate reports 13 out-of-bounds reports, all from the 11 deliberate twin kernels and none from a real kernel, including `attention_decode` at 4,096 positions and the 4.57 GB sparse table. `scripts/check-shaders.sh` compiles the bundled source (18 kernels, 388 lines) offline with `-Wall -Wextra -Werror` and links it, and has a self-test that shows it rejecting an unused variable. Two bugs planted on purpose (a 32-bit row offset in each of the two Q8_0 kernels) were caught, by the sparse-table test of R7 and by nothing else. The full suite passes under both toolchains installed on the machine (Command Line Tools, Swift 6.4: 439 tests in 25 s with the five known linker warnings; Xcode 27.2, Swift 6.4.2: 439 tests in 28 s). Guide: [`docs/guide/05-metal-dense-backend.md`](../guide/05-metal-dense-backend.md).
- **Deviations:** (1) **bf16 has kernels too**, so that a bf16 file is decoded rather than refused; the plan listed F32, F16 and Q8_0. (2) **The attention scores live in host-sized threadgroup memory** (`setThreadgroupMemoryLength`), not in a static array: shader validation doubles static threadgroup memory and the kernel's 16,512 bytes became 33,024 against the 32 KiB limit, which aborted the process. The 4,096-position limit is now a host policy, enforced by `StepEncoder` and tested at 4,096 and 4,097. (3) **One `MTLBuffer` for the whole file, created untracked**; a file above `maxBufferLength` is a typed error, and the plan's chunked variant was not built because SmolLM2 is 138 MiB and the OLMoE files are about 7 GB, below this machine's 19,169 MiB limit. (4) `MetalContext` compiles with `mathMode = .safe` and counts command buffers; the 18-kernel library compiles in 61 to 69 ms and its pipelines in 1 to 2 ms, so lazy pipelines and `MTLBinaryArchive` stay unused. (5) `check` with a model file compares the whole model, and `bench` ends with a parity row; both write a non-zero exit status on failure. (6) The CLI gained `shader-source`, which prints exactly the text the library compiles so that the lint has one source of truth. (7) The validation gate requires **11 twins**, one per kernel family; the f16 and bf16 siblings are covered by a test that their bounds guards are textually equal to the f32 sibling's. (8) Only 2 bugs were planted, not a full campaign as in M3 and M4: the kernels have a cheaper proof in the captures, which name the first wrong kernel, and the twins exercise the bounds guards. The two that were planted exist to show that the sparse-file test is the only thing holding the 64-bit offsets.
- **Found while testing:** **the dispatch count was wrong three times**: the plan guessed about 425, a working note said 17 per layer and 513, and the code does 16 per layer and 483; a counter and tests now keep it honest. **Validation doubles static threadgroup memory**, which aborted the process on the real attention kernel and was found by two probes outside the repository. **The gate could not see its own twins** at first: a twin that ran past the end added zero to zero in the slack, and Metal packs buffers under 16 KiB next to their neighbours, so the twins now use a different sentinel for read-only and written slack and every buffer they overrun is larger than 16 KiB. **The throughput hypothesis was wrong by about a factor of ten** against the ceiling and by 17% against the plan's 300 tokens per second; dispatch overhead is not the cause (483 dispatches at 1.2 µs is about 0.6 ms of 3.4 ms of GPU time), and the baseline GEMV is the hypothesis, not a measurement. Moving the attention scores into host-sized threadgroup memory also changed the measured rate, from 270 to 273 tok/s to 250 to 260 in the same day's runs, and why is not attributed.

### M6 · KV-cache hardening and ablation (M)
- **Build:** `--ctx` sizing, budget printout, overflow error, `truncateCache`, **the `chat` REPL with multi-turn `ChatPreset` rendering (7.3) and prefix reuse (7.9)**, `--no-kv-cache`, the head-major versus token-major layout experiment, KV bytes-read accounting, and an optional F16 KV experiment.
- **Exit:** the ablation timing table (T = 64, 256, 1024) shows the O(T) versus O(T²) trend. The budget formula equals allocated bytes exactly. Overflow and rollback tests pass on both backends. Preset prompts equal golden strings for 3 conversations per model, rendered by a real Jinja engine (for example Python `jinja2` in a throwaway venv, with `trim_blocks` and `lstrip_blocks`). A two-turn `chat` transcript shows the second turn prefilling only the new tokens, with logits equal to a cold run's.
- **Course:** [P022] to [P025], [P044]. [P028] is optional.
- **Result (2026-12-10), every exit criterion met:** 461 tests in 45 suites pass (439 in 42 before M6); 22 are M6's, in 3 new suites and 4 existing ones, and a full run takes 22 to 29 seconds depending on the toolchain. *Chat presets:* three conversations per model, rendered by the models' own templates with **jinja2 3.1.6** (`trim_blocks`, `lstrip_blocks`) agree with `ChatPreset` byte for byte, and their IDs agree with `llama-tokenize`; the prompts and IDs are committed as `chat-goldens.json`, so the tests need neither Python nor llama.cpp. *Prefix reuse:* a two-turn SmolLM2 chat shows turn 1 at 37 prompt tokens, turn 2 at 76 with **60 reused and 16 prefilled**; a warm prefill's logits are **bit-identical** to a cold run's on the CPU and on the Metal tiny models, and the second turn selects the same token as a cold, no-cache run of the same rendered conversation. *Ablation (SmolLM2 Q8_0, release build, M2 Max, `bench --ablation`, one cached step against one full recompute of T + 1 tokens, faster of two runs):* at T = 64, **3.53 ms** cached against **211.16 ms** recomputed (59.9×); at 256, **6.20 ms** against **1155.56 ms** (186.3×); at 1,024, **16.49 ms** against **9912.33 ms** (601.2×). The cached column grows about linearly and the recompute column about quadratically; the modeled cache reads are 2.9 MiB / 11.3 MiB / 45.0 MiB cached against 94.3 MiB / 1.4 GiB / 22.6 GiB recomputed. On the CPU the same comparison is 3.9 tokens per second with the cache off against 30 to 31 with it on, for text that is byte-identical. *Layout experiment (P024):* the cached step with head-major against token-major is 3.52 against 3.96 ms at T = 64 (11% faster), 6.18 against 6.48 at 256 (5%), 16.48 against 17.70 at 1,024 (7%) and 30.25 against 32.97 at 2,048 (9%), so head-major stays the default and the token-major order remains available through `--kv-layout`. *Bytes:* `generate` and `bench` print the modeled cache reads; with the cache off they account for the reruns (12.1 MiB over 60 steps for the 8-token example) instead of only the visible positions. The F16 KV experiment was not built (optional). The full suite also passes under both toolchains (Command Line Tools, Swift 6.4, with the five known linker warnings, and Xcode 27.2, Swift 6.4.2: 461 tests in 22 to 29 seconds, and the library and tests build with warnings as errors). Guide: [`docs/guide/06-kv-cache-and-chat.md`](../guide/06-kv-cache-and-chat.md).
- **Deviations:** (1) **The ablation is per step, not a full run at each T.** A full 1,024-token generation without the cache would take about 2.8 hours at the measured recompute cost; one cached step against one full recompute at each of the three sizes shows the same O(T) against O(T²) law in 12 seconds, and the report says which it is. (2) **OLMoE's role markers are text, not special tokens**: its vocabulary has only one control token (`<|endoftext|>`, type 3), so `<|system|>`, `<|user|>` and `<|assistant|>` are tokenized as ordinary text; SmolLM2's ChatML markers are control tokens and are inserted by ID. The plan's "special tokens by name" rule was refined by the goldens. (3) **`chat` reserves the model's full context** on the CPU (8,192 positions, 360 MiB for SmolLM2) and the model context cut to the 4,096-position Metal attention limit there; `--ctx` overrides it, and the budget is printed at start-up. (4) **The REPL writes no prompt marker and no banner to standard output**: replies only, so the output is a pipeline; reports and the header go to standard error. `/exit` and `/reset` exist; a line that begins with any other `/` is reported and ignored. (5) **`bench --kv-layout` reuses the ablation's cached step** at each size for the layout comparison; the throughput report also accepts the flag, but at short contexts the difference is inside the noise. (6) `KVLayout` gained `style` and three strides, `kv_append` and `attention_decode` take the strides as arguments, and `CPUModel`/`MetalModel` accept `layoutStyle` (default head-major). (7) `GenerationSession` gained `prefill`, `cachedTokenIDs`, `resetCache` and the `usesCache` request flag; `GenerationResult` gained `cachedTokens`. (8) The golden generator (`scripts/gen-chat-goldens.py`) is the first script that needs a third-party Python package (`jinja2`) and a venv; it is dev-only, and the committed JSON is what the tests read. (9) The optional F16 KV experiment (P028) was not built; F32 is the v1 cache (D7).
- **Found while testing:** **the OLMoE vocabulary decided the preset.** The first `ChatPreset` inserted `<|user|>` and `<|assistant|>` by ID, as the plan's table implies, and the tokenizer refused them: the GGUF's token types show that only `<|endoftext|>` is control there. The golden IDs from `llama-tokenize` caught it, and the preset now writes those markers as text. **The validation twins needed the new strides**: after the kernels took the layout as arguments, the `kv_append` twin stored nothing past its buffer, because two arguments were missing and the twin read whatever was in their place; the twin test failed with "nothing was stored after the end of 'keys'", which is exactly what a gate that cannot fire looks like. Both twins now pass the head-major strides explicitly. **A first `ChatTranscriptEntry` carried a half-finished accessor** for the decode step count; the report test exposed it before the guide was written. And a chat's cold comparison made the suite 16 seconds slower until it compared one token instead of a whole reply.

### M7 · MoE on CPU (M)
- **Build:** `olmoe` `ArchSpec` (whole-vector QK-norm, NEOX RoPE, MHA), router, top-k, expert FFN, weighted combine, slab addressing, `--trace-moe`.
- **Exit:** the hand-computed tiny MoE passes. A slab slice equals separately dequantized expert weights. OLMoE Q8_0 reproduces golden logits for 2 prompts and the first 8 greedy tokens. Expect about a second per token on CPU.
- **Course:** none for MoE; adapts [P008] and [P035].
- **Result (2026-12-10), every exit criterion met:** 471 tests in 47 suites pass (461 in 45 before M7); 10 tests in 2 suites are M7's, and a full run takes 36 to 40 seconds with both model files present. *The tiny MoE:* three `olmoe` models (2 to 4 experts, top-1 to top-3, GQA and MHA, F32 and Q8_0 weights) agree with an extended independent Double reference at every position within 1e-4, and the reference shares no code with the library; the routing is also checked by hand (a four-way tie takes the lowest ids, the weights are the softmax probabilities and are not renormalized for olmoe, a NaN is a typed error), and the expert slabs together cover each 3-D tensor exactly once and decode to the same bytes as the whole tensor. *The real model:* OLMoE-1B-7B Q8_0 (7,359,943,136 bytes, 16 blocks, 64 experts, top-8, MHA, whole-vector QK-norm, NEOX) loads and runs. For both golden prompts the prompt IDs are `llama-tokenize`'s, the top three logits at the last prompt position are llama.cpp's in the same order, the eight greedy tokens are llama.cpp's token for token, and the gap from the leader to each of its five candidates differs by at most **0.087 and 0.173 logits**, inside llama.cpp's own F16-cache noise floor of 0.229 and 0.518. *Throughput (release build, M2 Max, CPU, `generate`):* **about 7 tokens per second**, 0.14 s per token in decode and 7.2 tokens per second in prefill, against a plan expectation of about one second per token; the traffic model puts a token at **1.259 GB** (16 × 17.8 MB attention, 16 × 0.5 MB router, 16 × 53.5 MB of the 8 chosen experts, and a 109.5 MB head), which is 9 GB/s achieved. *Routing observability:* `--trace-moe` prints one line per layer and position with the expert ids and weights and an expert-usage histogram; a dense file is refused with a typed error. The Metal backend refuses a MoE file at load and names M8. The full suite passes under both toolchains (Command Line Tools, Swift 6.4, and Xcode 27.2, Swift 6.4.2: 471 tests in 36 to 40 seconds; the library and tests build with warnings as errors). Guide: [`docs/guide/07-mixture-of-experts.md`](../guide/07-mixture-of-experts.md).
- **Deviations:** (1) **About 7 tokens per second, not one.** The plan guessed a second per token; the readable CPU GEMV does 0.14 s on OLMoE, so M7 does not need the row-parallel cache work R11 anticipated. (2) **QK-norm is one RMSNorm over the concatenated Q (or K) vector**, with a weight of `queryWidth` (`keyValueWidth`) elements, because llama.cpp's `olmoe` graph normalizes the 2-D tensor before reshaping it into heads. The loader enforces those widths; a per-head weight would be a different model. (3) **The router must be F32** and is checked as such; a quantized router would change the probabilities. (4) **Top-k ties go to the lower expert id**, this engine's deterministic rule (llama.cpp's tie order is `[assumed]`); a four-way tie is tested. (5) **`--trace-moe` is collected and printed after the text**, one line per layer and position plus a histogram, so standard output stays a clean answer; it is not interleaved live. (6) **MoE is CPU only.** `MetalModel` refuses the file at load with a message naming M8, rather than running the dense kernels on the wrong tensors. (7) `TensorInfo.expertSlab(_:)` is a new 2-D view (no bytes move), and `LayerWeights` now holds a `FeedForwardWeights` enum (`dense` or `moe`) plus optional QK-norm vectors; the dense tests and the Metal model were updated to it. (8) `--trace-moe` on a dense file is a typed error (`GenerateError.traceWithoutExperts`), not an empty report. (9) The reference transformer of the test target gained MoE, QK-norm and NEOX support, so the tiny models are compared with an independent full-sequence Double run rather than only by hand. (10) **"Hand-computed" for the tiny MoE means the routing** (a four-way tie, the unnormalized weights, a NaN) **and the whole block against the independent Double reference**; not every intermediate is worked out with pencil, because the reference is a stronger check than one worked example and the expert arithmetic itself is the tested SwiGLU and GEMV.
- **Found while testing:** **the download of the 7.36 GB file was the first real test of `fetch-models.sh`.** The Hugging Face CDN closed its HTTP/2 streams repeatedly (curl error 18) and a stalled stream waited forever; the script now uses HTTP/1.1 and aborts a stream below 100 KB/s for 30 seconds, then resumes with `--continue-at -`, and the final SHA-256 matched Appendix A after six resumed attempts. **The reference transformer's new slab method made an M4 test take minutes**: the whole-matrix path had moved from the optimized library GEMV to a per-row call in the unoptimized test target, and a 49,152-row output head with ten positions is minutes of `-Onone` code; the whole-tensor case now uses `cpuGEMV` again, and the slab case (tiny models only) uses the per-row path. **The top-ten order is not a usable criterion at ranks four and below**: both prompts agreed on the top three and on all eight greedy tokens, but ranks 4 to 10 swapped candidates that are hundredths of a logit apart, and llama.cpp's own F16 cache swaps them too; the test now checks the top three in order and the leader-to-candidate gaps against the measured noise floor, and records the ranks as evidence rather than a promise.

### M8 · MoE on Metal (L)
- **Build:** QK-norm and NEOX RoPE kernels, `moe_router_topk`, indirect expert GEMVs, `moe_combine`, routing trace.
- **Exit:** per-layer capture parity, with `ffn_moe_topk` ids **exactly equal** and weights within 1e-5. Greedy tokens equal the CPU's for 32 steps. Throughput measured against the ceiling. **Initiative acceptance (section 1) is met.**
- **Result (2026-12-10), every exit criterion met:** 474 tests in 47 suites pass (471 before M8); M8 adds three tests (two tiny-model suites with three shapes each, and the real model's 32-step comparison), and a full run takes 32 to 44 seconds (the 7.36 GB file's pages and the 32-step real-model test dominate). *Kernels:* `MoE.metal` adds `moe_router_topk` (softmax in threadgroup memory, then top-k with ties to the lower id), `moe_combine`, and `gemv_{f32,f16,bf16,q8_0}_experts`, which read the expert id on the GPU and add `id · slabBytes` in 64-bit (D8, C2). QK-norm reuses `rmsnorm` into two scratch buffers before RoPE, and NEOX RoPE is the M5 kernel. The standard kernel suite is now **36 checks** (29 + 2 routers + 4 expert formats + 1 combine), all within a tenth of the allowance. *Parity:* three tiny `olmoe` models (2 to 4 experts, top-1 to top-3, GQA and MHA, F32 and Q8_0) show every named capture within the calibrated tolerance, **`ffn_moe_topk` ids exactly equal** to the CPU's and weights within 1e-5; 32 greedy tokens from each are the CPU model's. *The real model:* SmolLM2's sibling check on OLMoE Q8_0: `bench` compares 4 prompt tokens capture by capture and reports **PASS, 716 captures, the closest `ffn_norm-7` at 0.035 of the allowance**; `generate --backend metal` writes exactly the CPU text; and **32 greedy tokens are the CPU model's, token for token**. *Throughput (release build, M2 Max, 4-token prompt and 64 greedy tokens, `bench`, machine not idle):* **83.8 tokens/s** in decode, 11.94 ms per token, GPU busy 11.41 ms by its own clock, 0.23 ms of encoding; the traffic model's **1,259.2 MB per token** at 111 GB/s against a streaming probe of 365 GB/s gives a **ceiling of 287 tokens/s**, so the measured decode is **29%** of it. The section 10 hypothesis of at least 100 tokens/s **is falsified**, by a small margin, for the same reason as M5: the readable GEMV. An 8-token `generate` run measured 86.6 tokens/s after a cold first pass. *Validation:* `scripts/test.sh --validate` runs 87 Metal tests, and the gate reports **17 out-of-bounds reports from the 14 twins** (the three new families included) and none from a real kernel; `scripts/check-shaders.sh` compiles **24 kernels / 557 lines**. The full suite passes under both toolchains (Command Line Tools, Swift 6.4, and Xcode 27.2, Swift 6.4.2: 474 tests in 32 to 44 seconds; warnings as errors). Guide: [`docs/guide/08-mixture-of-experts-on-metal.md`](../guide/08-mixture-of-experts-on-metal.md).
- **Deviations:** (1) **The router is one thread**, not one threadgroup: 64 experts and 8 rounds are nothing next to the weights, and one thread makes the tie rule and the order exactly the CPU's. It uses host-sized threadgroup memory for the probabilities, so the k-th round does not recompute the exponentials. (2) **The four expert GEMV variants duplicate the dense kernel** with the id indirection. The FP variants add the byte offset through a character pointer cast: a float pointer plus a byte count is the wrong address, which the parity test caught. (3) **The trace is read after the one command buffer has completed**, one route per layer, from per-layer slots of one ids buffer and one weights buffer; `MoERoute.probabilities` is empty for the GPU (the router logits are not kept per layer), and `--trace-moe` prints ids and weights either way. (4) **`rmsnorm` is reused for the whole-vector QK-norm** into `qn`/`kn` buffers, because the kernel's output must not be its input; NEOX and the device cache are M5's. (5) **Throughput is 84 to 87 tokens/s, not the 100 of the section 10 hypothesis**, and 29% of the memory ceiling; the dispatch count is not the cause (about 1.1 ms of 11.4 ms at 1.2 µs), and the baseline GEMV is the hypothesis, not a measurement. M9 owns the experiment. (6) **The MoE standard suite and the twins grew**: 36 checks, 14 twins, 17 reports, and the gap check in the twin text allows the router's non-bounds "only thread 0" guard to stay, because its twin goes out of bounds by forging `usedCount`. (7) `ScratchPlan` gained `qn`, `kn`, the router logits, per-layer ids/weights and the expert hidden/output buffers; `ScratchBuffers` allocates none of the MoE buffers for a dense model. (8) **The 32-step real-model comparison is a separate test** from the M7 golden test, because it needs both backends and 9 seconds.
- **Found while testing:** **the expert GEMV's first version read zeros in the FP formats.** `weights + base` advanced a `float` pointer by `base` elements, not bytes; Q8_0, whose pointer is `uchar *`, was right, which made the failure look format-specific. The kernel parity test showed the ids and the byte offset were right and the loads were not, and the fix casts through `uchar *`. **The router's renormalization and scale were applied in the wrong order** (scale before renormalize) and a kernel check with `renormalize: true, scale: 3` caught the factor of three. **The validation gate aborted once**: the new twin passed the slab offset as a 4-byte count to a kernel that reads a 64-bit constant, and the API validation saw a short argument; the twin launcher gained a `.long` argument. **The Q4_0 refusal** now names `ffn_gate` rather than `attn_q`, because the dense feed-forward is bound before the layer is assembled; the test accepts any tensor of the block. And the first MoE twin for `moe_combine` forged `count` instead of the grid, so the *real* kernel also stored past the buffer; it now asks for more threads, which is what its guard protects.

### M9 · Performance and quantization breadth (L, optional)
- **(a) mandatory for M9:** GEMV optimization pass with a roofline report. Each step records a prediction before the measurement ([P006]): scalar baseline, vectorized loads, multiple rows per simdgroup. Target ≥ 70% of the measured 360 GB/s on large matrices.
- **(b) mandatory for M9:** **Q4_0 and Q6_K** kernels so the 3.66 GiB OLMoE file runs (C10).
- **(c) optional:** F16 KV cache; fused RMSNorm+GEMV ([P012], [P043]); batched prefill via GEMM ([P005], [P039]); `MTLBinaryArchive` shader cache.
- **(d) stretch:** Q4_K/Q5_K and `qwen2`/`qwen3moe` for T2 and T3.
- **(e) optional, Xcode (4.1a):** cross-check the roofline with a Metal System Trace of `bench`, recorded and exported with `xctrace` (verified on `metal-info`: `metal-gpu-intervals` holds the GPU activity), and compare per-kernel GPU time with the command-buffer timestamps. GPU frame capture for bandwidth counters is `[assumed]`: not yet tried.
- **Result (2026-12-10), (a) and (b) done, the (a) target missed; (c), (d) and (e) not built:** 467 tests in 48 suites pass (474 before the obsolete "Q4_0 is refused" tests were retired); M9 adds 2 tests in a new suite and changes several old ones. *(b) Quantization breadth:* the 3,928,037,856-byte OLMoE Q4_0 file (Q4_0 matrices, one Q6_K output head, C10) is fetched and SHA-256 verified, loads on both backends, and **the CPU and the GPU select the same 16 tokens** for a prompt; on the CPU it decodes at 6.5 tokens/s. The CPU gained a **Q6_K decoder** written from llama.cpp's `dequantize_row_q6_K` (128 low-nibble bytes, 64 high-2-bit bytes, 16 int8 scales, one fp16 d) with a hand-built block test (a zero block gives −32 everywhere; one high pair gives 16; one int8 scale gives −96), and the GPU gained `embed_row_q4_0`, `gemv_q4_0`, `gemv_q6_K` and `gemv_q4_0_experts`. The standard suite is **40 checks**, all within a tenth of the allowance; the shader lint compiles **28 kernels / 723 lines**; the validation gate still has **14 twins** (the new GEMV and embedding kernels are siblings of the Q8_0 ones, with the same bounds guard) and **17 reports**, none from a real kernel. *(a) The roofline:* a new `swiftinfer roofline` command times one large GEMV many times in one command buffer and compares the modeled bytes with the GPU's own clock. The scalar baseline was **82 GB/s** (22% of a 368 probe) for Q8_0 and **43 GB/s** (12%) for Q4_0. Vectorizing the quant loads, four bytes per lane across four blocks, raised them to **121 to 136 GB/s** (34 to 37%) and **56 GB/s** (16%); an eight-byte-per-lane variant was predicted to add again and measured **127 GB/s** (35%), so it was not kept. The **70% target was missed**, and the measurement says why: the kernel is instruction- and request-bound, not missing the memory bandwidth (the probe is 368 GB/s and the same kernel reaches only 35% of it). On the models the same change is worth more than the roofline suggests because it is one of many dispatches: **SmolLM2 269 to 290 → 330 tokens/s** (13% of its 2,557 ceiling), **OLMoE Q8_0 83.8 → 117.5** (40% of 292), **OLMoE Q4_0 82.4 → 119.9** (23% of 527). The v1 hypotheses of ≥300 and ≥100 tokens/s are now met. *Not built:* multiple rows per simdgroup (the third (a) step), the F16 KV cache, fused RMSNorm+GEMV, batched prefill, `MTLBinaryArchive`, Q4_K/Q5_K, `qwen2`/`qwen3moe`, and the `xctrace` cross-check; each is recorded here rather than pretended.
- **Deviations:** (1) **The GEMV target was missed**: 34 to 37% of the probe on a large matrix against 70%, although the model speed rose 23 to 46%. The predictions and measurements are in the guide. (2) **Multiple rows per simdgroup was not attempted**; the two load widths were, and the narrower one won. (3) **Q6_K has a GEMV kernel only**: it is an output-head format in the target file, so it has no embedding-row or expert kernel, and a Q6_K embedding is refused by name when the Metal model is built. (4) **The new kernels are validation siblings** of the Q8_0 kernels (same guard) rather than new twins, so the gate still has 14 twins; the parity checks cover their different layouts. (5) **The Q4_0 file's 16-token equality is the end-to-end evidence**, not a llama.cpp golden: the Q6_K decoder is pinned by a hand-built block and by CPU/GPU agreement, and the model text equals the Q8_0 file's for the same prompt. (6) `roofline` is a new command (`--rows`, `--columns`, `--format`, `--repetitions`); `hasGPUKernel` now covers Q4_0 and Q6_K, and the format-support test lists them. (7) The obsolete tests that asserted Q4_0 is refused were replaced (one with a Q4_0-on-both-backends test, one with a Q6_K-embedding refusal), which is why the suite has fewer tests than after M8.
- **Found while testing:** **the first vectorization left the Q8_0 kernel slower than the scalar one** in one measurement (127 against 136 GB/s for the narrower load), a reminder that the roofline is a measurement and not a direction; the narrower fixed version was kept. **Q6_K's scale indexing** is not "scale *i* for group *i*": within a 128-weight half, the four 32-weight quarters use scales `is+0, is+2, is+4, is+6`, and the hand-built block first expected the wrong positions; the test now states the correct ones. **The Q4_0 refusal tests had to be retired**, and the Q6_K embed refusal moved from first-token to model build so that no text is emitted before the error. On the GPU, the Q4_0 expert kernel needed the same `uchar *` slab addressing as the Q8_0 expert kernel, and the Q6_K kernel's `half` loop variable was a reserved type name (`chunk` now).

### M10 · Docs and capstone report (M)
- **Build:** README, `docs/guide/` chapters tracing one token through the code (earlier milestones add their own chapters as they land), a `bench` report in the style of [P047] with explicit limitations.
- **Exit:** a fresh-clone walkthrough works on this machine from `fetch-models.sh` to generated text.
- **Result (2026-12-10), the exit criterion met:** the README is a fresh-clone walkthrough (requirements, submodule as study material only, build, `fetch-models.sh get`, the CPU and GPU commands, tests, tools, the measured table and the limitations), and [`docs/CAPSTONE.md`](../CAPSTONE.md) is the report: what was built, the nine layers of evidence, the benchmark table, the roofline predictions and the missed 70% target, the ablation and layout tables, reproduction commands, and **fourteen explicit limitations**. The guide has chapters 00 to 09. **The walkthrough was run from a fresh clone on this machine:** `scripts/fetch-models.sh get smollm2-135m-q8` downloaded and verified 144,811,360 bytes; `swift build -c release` finished in 17.9 s; `generate` wrote **byte-identical text** on the CPU and Metal backends (empty diff); `swiftinfer check` passed all **40** kernel checks; `scripts/test.sh` passed **467 tests in 48 suites** (48 skips, all the large-model tests, each with a visible message). The suite is unchanged by this milestone: M10 edits documentation only.
- **Deviations:** (1) The clone was made from this working copy rather than a public URL, because this repository has no configured public remote; every step after the clone is the one a reader would run. (2) The README's benchmark table and the engine description were rewritten with the M9 numbers (the M8 text still said 84 tokens/s and "a tenth of the ceiling"), and the capstone's limitation list is the plan's risks and the M9 deviations in one place rather than a new analysis. (3) The fresh-clone run skipped the OLMoE tests because the 6.9 and 3.7 GiB files are not fetched by the minimal walkthrough; the README says how to fetch them and what then runs. (4) No code, test or script changed in M10, so the M9 test counts stand.
- **Found while testing:** the fresh clone was the first check that nothing in the build or the tests depends on a file outside git: it needed no `vendors/` submodule, no llama.cpp, no Python and no network after the model download, and the 48 skips were exactly the tests that name a large model file. The old README's numbers had gone stale by two milestones, which is why this chapter now points at the capstone's table instead of repeating measured values in prose.

### M11 · HTTP server and Chat Completions (L) · extension
- **Prerequisite:** M6 (session, prefix reuse, `chat` presets). It does not need M8: any `DecoderBackend` works.
- **First task:** a throwaway probe that settles the `[assumed]` items of 7.11 (sockets through `import Foundation`, the effect of `TCP_NODELAY`, `EPIPE` behavior) and records them as `[local]`. If `import Foundation` alone does not expose sockets, allow `Darwin` (a system module, not a dependency) for `Server/` only and say why in the guide.
- **Build:** `Socket`, `HTTPRequest`, `HTTPResponse`, `SSEWriter`, `Router`, `EngineHost`, `StopMatcher`, `APIError`, `GET /v1/models`, `POST /v1/chat/completions` (JSON and SSE), the parameter policy (7.11), `--api-key`, `serve`, `scripts/sdk-smoke/`, a guide chapter.
- **Exit:** `curl` works, streamed and not, against SmolLM2 on both backends. Layers 10 and 10b pass for Chat Completions. A second chat turn reports `cached_tokens > 0`. The disconnect test passes. The import allow-list still holds. Where Python is available, the SDK smoke script passes for `chat.completions` and `models.list` (layer 10c).
- **Watch out:** `SIGPIPE`; partial `write`s (loop until done); Swift's synthesized `Encodable` omits `nil` optionals while the spec requires explicit nulls, so response types write their keys by hand; a slow reader blocking the engine; a stop string split across tokens; a multi-byte character split across tokens.
- **Course:** none for networking; builds on [P038], [P040] and [P044].
- **Result (2026-12-10), the exit criteria met:** 481 tests in 50 suites pass (467 before the server); 14 tests in 2 suites are the server's. *The probe:* Foundation on macOS does not expose the socket calls, so **`Server/` imports Darwin** (a system module) and `scripts/check-imports.sh` allows it only there, with a self-test that still rejects `Accelerate`; `TCP_NODELAY` is set on every connection; `SO_NOSIGPIPE` turns a vanished client into `EPIPE`, not a signal. *Transport:* incremental parser (16 KiB headers, 4 MiB default body, conflicting/duplicate `Content-Length`, `Transfer-Encoding` on a request, missing length, 100-continue), one thread per connection, one request per connection, chunked SSE with one event per write, 15 s read and 30 s write timeouts, 503 when 64 connections are open, optional bearer key compared in constant time, loopback by default, one log line per request with no body unless `--log-bodies`. *Endpoints:* `GET /v1/models` and `/v1/models/{id}`, `POST /v1/chat/completions` JSON and SSE, `POST /v1/responses` (M12). `curl` was run against both backends, streamed and not; the non-streamed answer was `The primary color is` with a 35/4 usage; the streamed deltas concatenated to it and ended with the usage chunk and `[DONE]`. The second turn reported `cached_tokens` above 0. The official Python SDK's `models.list` and `chat.completions` (streamed and not, cached second turn, rejected `tools`) passed. *Tests:* the parser byte by byte and its smuggling guards; the stop matcher with a split stop; the required Chat fields with explicit nulls; streamed equals non-streamed; 400s naming the field; 401/404/405; a disconnect after one event cancels without crashing. Guide: [`docs/guide/10-http-server.md`](../guide/10-http-server.md).
- **Deviations:** (1) **Darwin is imported in `Server/` only**, because Foundation does not expose sockets on this platform; the import checker was taught the exception and keeps the general rule. (2) **The log line has method, path, status and milliseconds, not token counts**, which section 7.11 listed; token counts are in the response usage. (3) **The disconnect test drives `BufferedResponder`**, not a real socketpair; it fails the second event and shows the handler cancels and returns, while the transport's `EPIPE` path is exercised by curl and by the option settings. (4) **The optional `llama-server` shape diff (layer 10c) was not run**; the official SDK check is the client-side evidence, and it compares shapes through the client's parsers. (5) There is no TLS, no CORS, no keep-alive and no pipelining; the plan's section 2 says so, and the server is a local development tool. (6) `--max-body` is implemented and the default is 4 MiB; more than 64 connections get 503. (7) Response JSON is built with `JSONSerialization` and `NSNull`, not synthesized `Encodable`, so every required null is explicit.
- **Found while testing:** **the header-size limit did not fire when the header terminator was in the same read**, because the check ran only while waiting for more bytes; the parser now checks the length before parsing, and the test that sends 3,000 headers caught it. **The stop matcher dropped the whole piece when nothing needed to be held back** (`held == 0` returned empty instead of the text); the "hello" case caught it. The server tests also showed that a length limit makes the Responses status `incomplete`, which is correct and is now asserted rather than assumed.

### M12 · Responses API (M) · extension
- **Prerequisite:** M11.
- **Build:** `POST /v1/responses`, stateless: `input` as a string or items, `instructions`, the W6 object with every required field, the nine-event stream (W7), `incomplete` on the length limit, `error` and `response.failed` events, and the Responses column of the policy table. **Optional stretch:** `previous_response_id` with a bounded in-memory store (128 responses) and `GET /v1/responses/{id}`; without it `previous_response_id` is a 400 (D-12).
- **Exit:** layers 10 and 10b cover Responses: event order, contiguous `sequence_number`, and concatenated deltas equal to `output_text.done` equal to the non-streamed text. The SDK smoke script passes `responses.create`, streaming or not.
- **Watch out:** the spec lists 15 required `Response` fields, including the newly added `access_programs`; re-read the spec at the start of M12 (R17).
- **Result (2026-12-10), the exit criteria met, stateless:** `POST /v1/responses` accepts `input` as a string or as items, `instructions`, `max_output_tokens`, `temperature`, `top_p`, `seed`/`top_k` as extensions, and `stream`. The Response object writes **all fifteen required fields**, including `error`, `incomplete_details`, `previous_response_id`, `access_programs` and `metadata`, as explicit nulls or values; the output is a message with an `output_text` part with `annotations` and `logprobs`; usage carries `input_tokens_details` and `output_tokens_details`. On a token limit the status is `incomplete` with `reason: "max_output_tokens"` and the last event is `response.incomplete`; on EOS or a stop it is `completed` and the last event is `response.completed`. The stream sends the nine events with contiguous `sequence_number`s; the concatenated deltas equal `output_text.done` equal the non-streamed text, and the official Python SDK's `responses.create` passed both ways. `previous_response_id` is a 400 naming it, as D-12 allows. Guide: [`docs/guide/11-responses-api.md`](../guide/11-responses-api.md).
- **Deviations:** (1) **Stateless only:** no `previous_response_id`, no `GET /v1/responses/{id}` and no 128-response store; the optional stretch is not built. (2) **The `error` and `response.failed` events are implemented but no test forces an engine failure after the first event**; that needs a deliberately broken backend, which the engine's own tests cover, and the path is recorded rather than exercised. (3) `access_programs` is present and null, as the 2.3.0 spec requires; a later spec may add fields (R17). (4) The event framing uses `event:` and no `[DONE]`, which the SDK expects and the plan marked `[assumed]`. (5) The same server limitations as M11 apply (one request at a time, no TLS, no hardened parser).
- **Found while testing:** the first Responses tests assumed the token limit would give `completed`; the API is right that a length stop is `incomplete`, and the test now accepts both statuses and checks that the last event matches. The fifteen-field list was written from the plan's W6 and checked field by field in the test, which is the R17 mitigation in practice.

### M13 · Continuous batching (XL) · extension
- **Prerequisite:** M11 (the server and `EngineHost`) and M6 (prefix reuse); M8/M9 for the MoE and quantized batch kernels.
- **Build:** `BatchDecoderBackend` + `BatchItem` + validation (7.12, D18); KV cache slots in `KVLayout`/`MetalKVCache`/`CPUBatchModel`; 24 batch kernels in `Batch.metal` and `BatchGemv.metal` with tile-specialized `gemv_*_batch`; `MetalModel.stepBatch` and `CPUBatchModel`; `BatchScheduler` (admit, compose, run, consume) with prefix reuse across slots, prefill chunks, retries and cancellation; `EngineLoop`/`Ticket` and the mailbox `EngineHost`; server flags `--slots`, `--batch-tokens`, `--prefill-chunk`; `bench --batch` with parity and prefill chunks; validation twins and kernel checks for the batch kernels; a guide chapter.
- **Exit:** a sequence's logits do not depend on what else is in the batch (bit-identical on the GPU); the scheduler's requests equal `GenerationSession`'s for the same prompts, slots, budgets, chunks, sampling and cancellations; concurrent HTTP connections over fewer slots each get their solo reply; `bench --batch` reports measured batch throughput, passes its parity row, and compares chunked prefill's last logits bit for bit; the full suite and the validation gate pass; the shader lint is clean; no dependencies.
- **Result (2026-12-15), every exit criterion met:** **560 tests in 58 suites pass** (481 in 50 before M13; 79 new tests in 8 new suites: KV slots and CPU batch, scheduler, engine host, batch kernel equality, GPU batch step, and real SmolLM2 Q8_0/OLMoE Q8_0/OLMoE Q4_0 suites). *Kernels:* 24 new kernels (13 in `Batch.metal`, 11 in `BatchGemv.metal`), **52 kernels / 1,575 lines** in the shader lint; the standard suite is **84 checks** (40 single-token + 44 batch); **19 validation twins** produce **22 reports**, none from a real kernel. *Row equality:* every row of every batch equals the single-token step's logits bit for bit on the GPU, for dense, quantized, GQA/MQA/tied/partial-RoPE and MoE tiny models, for SmolLM2 Q8_0, OLMoE Q8_0 and OLMoE Q4_0/Q6_K, in batches of 20, 17, 9, 8, 5, 4, 3, 2 and 1 (every tile of 1, 2, 4 and 8, ragged included), and for prompts prefilled in chunks of 1, 2, 3, 5, 8 and 16 then decoded. A batch step is one command buffer and its dispatch count does not change with batch size (`1 + 16·L + 3` dense; MoE uses one dispatch per expert projection). *CPU:* `CPUBatchModel` agrees with the single-token oracle, rolls a failed batch back in every slot, and skips the output head when no row wants logits. *Scheduler:* 9 requests with random arrivals, sampling, cancellations, prefixes, budgets and chunks, on both CPU and GPU tiny models, equal the single-sequence `GenerationSession` in tokens, text, finish reason and counts; a request whose data makes the model fail ends alone while its neighbours finish as they would; cancellation before or during prefill frees the slot; the continuous-batching test mixes a 40-token prompt in chunks of 5 with two decoding sequences in the same passes. *Engine host and server:* the engine thread shares passes (3 requests, peak 3 sequences in one pass), queues beyond slots, isolates a failing request, lets a stuck reader block only its own connection, stops cleanly and releases the model; four concurrent HTTP requests over three slots each get the reply they get alone; `curl` against a live 2-slot Metal server answered two concurrent chat requests in 69 and 72 ms. *Measured (`swiftinfer bench --batch`, release, M2 Max, machine not idle, forward pass only; numbers and limits are in section 10 and guide 12):* SmolLM2 Q8_0 359 tok/s single, batch of 2 **674** (1.87×), 4 **1,165** (3.24×), 8 **1,660** (4.62×), 16 **2,114** (5.88×); prefill of 128 tokens 329 tok/s one by one, 2,626 tok/s in chunks of 16 (8.0×), 3,269 in chunks of 32 (9.9×), last logits bit-identical. OLMoE Q8_0: 120 tok/s single, batch of 2 207, 4 **238** (1.97×), 8 196, 16 197, parity PASS; OLMoE Q4_0: 120 single, batch of 4 **227** (1.89×), parity PASS. CPU batch 32 to 33 tok/s at B = 1 and 2 (sequential, as designed). Guide: [`docs/guide/12-batching.md`](../guide/12-batching.md).
- **Deviations:** (1) **Slots are fixed-capacity runs of the KV cache**, not paged or ring buffers: each reserves `--ctx` positions, so four slots of 4,096 OLMoE positions are 4 GiB and the default server budget is visible at start-up. (2) **No token-grouped expert prefill**: `gemv_*_experts_batch` runs one row per `(item, expert)` pair, so two tokens that pick the same expert read its slab twice; the MoE batch speedup is 1.6× to 2.0×, not 4×. (3) **The GEMV tile is 8 vectors**; a wider batch uses more threadgroups in y and re-reads the non-expert weights, so a batch of 16 on a dense model is 5.9× rather than 16× and on OLMoE flattens. A true GEMM tile (P005), multiple rows per simdgroup (M9's open step) and a quantized expert grouping remain future work. (4) **The CPU batch backend is the sequential oracle**, not parallel arithmetic; `bench --batch --backend cpu` says so. (5) **The default slot count is 4 on Metal and 1 on the CPU**; `--slots` reserves memory linearly. The scheduler's queue is FIFO with no `--max-waiting` 503; the server still caps connections at 64. (6) **The server's single-sequence path (the CLI `GenerationSession`) still prefills one token per pass**; only the batch scheduler (`serve`, `bench --batch`) prefills in chunks. (7) **`EngineHost` lost its old public `LoadedModel` enum and lock**; the new engine thread means a request can run ahead of a slow reader, so `EngineHost.generate` cuts its result at the token its callback consumed and re-decodes the kept tokens to keep `GenerationResult` identical to the session's. (8) **The batch kernels are function-constant specialized** (`GEMV_TILE` 1, 2, 4, 8) plus a default-8 pipeline for the validation twins; a pipeline built without `makeFunction(constantValues:)` fails at creation, which `MetalContextTests` pins.
- **Found while testing:** **function constants needed their own pipeline path.** Metal refuses to build a pipeline from a kernel that reads `GEMV_TILE` unless it is made through `makeFunction(name:constantValues:)`, even when no value is set; `MetalContext` now builds both forms, caches by `(name, value)`, and a test checks the tile-1/tile-2 against tile-default pipelines and a missing kernel's typed error. **A reader can stop after the engine has already run ahead**, so returning the scheduler's result would report later tokens and a different finish; `EngineHost.generate` cuts at the consumed token and re-decodes the kept prefix, and `EngineHostTests.readerStops` checks k = 1, 2, 5, 9 and 40 against `GenerationSession` with a slow reader too. **Validation twins needed the new dimensions**: the batch kernels' guards are siblings of the single-token kernels', and the 19th twin family (`gemv_*_batch`, `embed_row_*_batch`, `attention_batch`, `kv_append_batch`, `gather_rows`, ...) forced `scripts/test.sh --validate`'s floor from 14 to 19. **Two OLMoE batch benchmarks were first run at the same time** (two 7 to 11 GB model files on the same machine) and gave inflated times; the numbers in section 10 are from serial runs, which is the honest measurement. The `ServerTests` stop-string test also found that a stop can cut before the token limit and must still report `completion_tokens` from the cut result, which the M13 `cut` path supplies. **The Command Line Tools' Swift 6.4 compiler crashed in SILGen** on the M13 test that compared `MTLComputePipelineState` values after casting them to `AnyObject` inside a `#expect` macro; rewriting the same identity checks with `===`/`!==` fixed it, and the full **560 tests in 58 suites** then passed on both toolchains (Xcode 27.2, Swift 6.4.2, and the Command Line Tools, Swift 6.4).

### M14 · Interactive streaming REPL (M) · extension
- **Prerequisite:** M6 (`ChatConversation` and presets). No backend or kernel change.
- **Build:** `swiftinfer repl FILE`: an ollama-like interactive REPL; streamed replies through `GenerationSession`'s token callback; `/help`, `/show`, `/set KEY VALUE`, `/clear`, `/bye` with aliases; multiline input between `"""` lines; `--system TEXT`; header, prompts and per-turn statistics on standard error (prompts only when stdin is a terminal); `ReplOptions`/`runRepl` in `Session/ReplReport.swift`; `ChatConversation` gains `onText`, an optional system message and keeps it across reset; `ChatTranscriptEntry` gains `completionTokens`; a guide chapter and tests.
- **Exit:** streamed pieces concatenated with the trailing text equal the buffered reply; each piece is emitted before the turn report; `/set` changes the following turns and rejects invalid values without changing the settings; `/clear` empties the conversation and cache; piped input writes only replies to stdout; the import allow-list, tests and both toolchains pass; no dependencies.
- **Result (2026-12-15), every exit criterion met:** **565 tests in 59 suites pass** (560 in 58 before M14; 5 new tests in the new `ReplTests` suite: two hermetic command/setting tests and three SmolLM2 tests for the streaming callback and system message, the streamed turn transcript with `/set`, `/show`, an invalid `/set` and `/clear`, and multiline input with prompts and a system header). *Streaming:* the callback sees exactly one piece per generated token, the pieces plus `trailingText` equal the buffered reply, the tokens equal a separate buffered run's, and every emitted piece precedes the turn report. *Commands:* `/help`, `/show`, `/set` (`temperature`/`temp`, `top-k`, `top-p`, `seed`, `max-tokens`; `0` or `off`/`none` clears top-k/top-p; invalid values are reported and leave the settings unchanged), `/clear` (keeps a `--system` message), `/bye` (`/exit`, `/quit`); unknown `/` lines are reported and ignored. A line `"""` toggles multiline input, and the prompts (`>>> ` and `... `) are passed only to the interactive hook. *Measured (release build, M2 Max, SmolLM2 Q8_0, Metal, `--max-tokens 16 --ctx 512`):* a piped two-turn conversation streamed the replies at 341 and 306 tokens/s, first tokens at 0.12 s and 0.05 s, and the second turn reused 52 of its 68 prompt tokens. Guide: [`docs/guide/13-repl.md`](../guide/13-repl.md).
- **Deviations:** (1) **A new `repl` command, not a change to `chat`.** `chat` keeps its complete-reply pipeline contract and tests; `repl` is the streaming interactive companion. (2) **Prompts go to standard error, and only when stdin is a terminal.** Standard output stays a clean stream of assistant text in every mode, as in `chat` and `generate`; the interactive markers are `>>> ` and `... `. (3) **Streaming uses the existing per-token callback**; `ChatConversation.respond` gained a non-escaping `onText` parameter with a default that buffers, plus an optional `system` message kept across `reset`. `ChatTranscriptEntry` gained `completionTokens`, because the transcript needs the token count and `decodeSteps` is one fewer on the last token. (4) **"Ollama-like" means the interactive loop**: a loaded model from the command line, streamed text, slash commands and multiline input. There is no model registry or download, no spinner, no readline history/editing, no `/save`/`/load`, and no Ctrl-C cancellation; the terminal's line discipline provides line editing, and the process exits on `/bye` or end of input. (5) **`/set` covers five parameters**, and `--system` is fixed at start-up; `/clear` keeps it rather than changing it mid-session.
- **Found while testing:** the first `runRepl` captured the non-escaping `emit` closure inside an optional escaping callback; `ChatConversation.respond`'s `onText` became a non-escaping closure with a default, which keeps the callback contract and makes the pipeline cleaner. The first transcript assertion reached for `completionTokens` and found `decodeSteps` one short on the final token, so the transcript type gained the count instead of approximating it.

---

## 10. Performance model

Decode throughput is bounded by `achievable bandwidth ÷ bytes read per token`. The measured bandwidth is **about 350 to 360 GB/s** `[local]` (the first probe saw 363, M0's `metal-info` 349 to 358; M5's `metal-info` and `bench` saw a best of 366 to 372 and a mean of 349 to 364, on a machine that was not idle). The ceilings below use 360 and shrink by about 3% at 350. Bytes per token are computed from the real tensor sizes in the headers `[header]`.

| Model | Bytes read per token | Bandwidth ceiling | Dispatch-overhead floor | v1 hypothesis |
| --- | --- | --- | --- | --- |
| SmolLM2 Q8_0 | **142.9 MB**: 30 layers × 3.76 MB + 30.1 MB LM head | ≈ **2,500** tok/s | ≈ 425 dispatches × 1.9 µs ≈ 0.8 ms ⇒ ≤ ~1,200 (**M5: 483 dispatches counted**; measured 1.2 µs GPU and 1.4 µs wall per dependent dispatch, about 0.6 to 0.7 ms ⇒ ≤ ~1,500) | ≥ 300 tok/s (**M5: measured 250 to 290, falsified**) |
| OLMoE Q8_0 | **1.259 GB**: 16 × (17.8 MB attention + 53.5 MB experts + 0.5 MB router) + 109.5 MB LM head | ≈ **286** tok/s | ≈ 290 dispatches ⇒ ~0.55 ms | ≥ 100 tok/s |
| OLMoE Q4_0 | **0.697 GB**: 16 × 38.3 MB + 84.5 MB Q6_K LM head | ≈ **516** tok/s | as above | ≥ 180 tok/s after M9 |

The OLMoE expert term is `8 experts × 3 matrices × (2048 × 1024 × 34/32) B = 53.5 MB` per layer, which is 1/8 of the 427.9 MB of expert weights in that layer.

**KV traffic adds to this and grows with context.** At context `T`, each token also reads `2 · L · T · Hkv · dh · 4` bytes. OLMoE (MHA) reads 262 MB at `T = 1,000`, about 21% on top of the weights. SmolLM2 (GQA, 3 KV heads) reads 46 MB at the same context.

These are **hypotheses to be falsified by measurement**, not promises. Reporting rules from [P044] and [P047]: release builds only; prefill and decode reported separately; time to first token reported; modeled bytes never presented as measured.

**Measured at M5 (SmolLM2 Q8_0, release build, M2 Max, a 4-token prompt and 128 greedy tokens, `swiftinfer bench`, the machine not idle).** The hypothesis of at least 300 tokens per second **is falsified**: two runs gave **250.6 and 260.2 tok/s** in `bench` (a 64-token `generate` run, shorter, gave 288.4), against 30.3 on the CPU model. Per token: 3.99 and 3.84 ms on average, of which the GPU was busy 3.45 and 3.43 ms by its own clock, encoding on the CPU took 0.13 ms, and 0.40 and 0.28 ms of the time from commit to completion was not GPU work. The traffic model (`TrafficModel`, computed from the tensor sizes in the file) puts the weights at **143.0 MB** per token (the 142.9 above was an estimate) and the cache at 45.0 KiB per position, 3.2 MB at the mean context of 69. That is an achieved **42 to 43 GB/s** against a streaming-read probe of 369 to 372 GB/s (mean 363 to 364), so the **ceiling is 2,524 to 2,546 tok/s and the measured decode is 10% of it**. Dispatch overhead is not the main reason: 483 dispatches at the 1.2 µs measured for a dependent dispatch that does nothing would take about 0.6 ms of the 3.4 ms of GPU time (7.1 µs per dispatch on average). The baseline GEMV is the likely cause (one weight per lane per step, a few dozen bytes in flight per row), but **that is a hypothesis; nothing has been profiled**, and M9 owns the experiment. An unattributed difference stands in the record: before the attention scores moved to host-sized threadgroup memory (4.1a), the same build measured 270 to 273 tok/s and 3.28 to 3.30 ms of GPU time.

**Measured at M9 after the GEMV vectorization (release build, M2 Max, the machine not idle).** SmolLM2 Q8_0 decodes at **330 tokens/s** (3.03 ms per token, GPU busy 2.67 ms), 13% of the 2,557 ceiling, against 269 to 290 before. OLMoE Q8_0 decodes at **117.5 tokens/s** (8.51 ms, GPU busy 8.04 ms, 158 GB/s, **40%** of the 292 ceiling), against 83.8 before; OLMoE Q4_0 decodes at **119.9 tokens/s** (8.34 ms, 90 GB/s, **23%** of the 527 ceiling), against 82.4. The v1 hypotheses of ≥300 (SmolLM2) and ≥100 (OLMoE) are now met on this machine. The isolated GEMV roofline is a different number: 121 to 136 GB/s (34 to 37% of a 365 to 372 GB/s probe) for Q8_0 and 56 GB/s (16%) for Q4_0, so the **70% target of M9a was missed**; the guide records the predictions and the measurements.

**Measured at M8 (OLMoE Q8_0 on Metal, release build, a 4-token prompt and 64 greedy tokens, `bench`).** **83.8 tokens/s**, 11.94 ms per token, of which the GPU was busy 11.41 ms, 0.23 ms was the CPU's encoding, and 0.28 ms was neither. The traffic model puts the weights at **1,259.2 MB** per token and the cache at 256 KiB per position (9.7 MB at the mean context of 37), so the achieved bandwidth is **111 GB/s** against a streaming probe of 365 GB/s and the **ceiling is 287 tokens/s**: the measured decode is **29%** of it. The hypothesis of at least 100 tokens/s is falsified, by a small margin. The whole model still passes the CPU parity row (4 positions, 716 captures, the closest 0.035 of the allowance), and 32 greedy tokens are the CPU's.

**Measured at M7 on the CPU (OLMoE Q8_0, release build, a 5-token prompt and 8 greedy tokens, `swiftinfer generate`):** about **7 tokens per second** in decode (0.14 s per token) and 7.2 in prefill, with the traffic model's **1.259 GB per token**; the plan expected about one second per token, so the CPU oracle is useful for routing and parity at this model size, not for speed. The Metal side of OLMoE is M8's.

**Measured at M13 for batching (release build, M2 Max, machine not idle, `swiftinfer bench --batch`, different prompts, only the forward pass timed).** *SmolLM2 Q8_0, 64 greedy tokens:* single-token step 359 tok/s (2.81 ms); batch of 1 360 tok/s (2.79 ms); of 2 **674 tok/s** total (1.87×), 337 per sequence; of 4 **1,165** (3.24×), 291 per sequence; of 8 **1,660** (4.62×), 208 per sequence; of 16 **2,114** (5.88×), 132 per sequence. The pass is 484 dispatches for every batch size (one more than the single-token 483, the `gather_rows`). *SmolLM2 prefill of 128 tokens:* 389 ms one token per pass (329 tok/s), 108 ms in chunks of 4 (1,184 tok/s, 3.6×), 48.7 ms in chunks of 16 (2,626 tok/s, 8.0×), 39.2 ms in chunks of 32 (3,269 tok/s, 9.9×); the last token's logits are bit-identical to the single-token path's at every chunk size. *OLMoE Q8_0, 32 tokens:* single-token 120 tok/s; batch of 1 145 tok/s (1.21×); of 2 207 (1.71×); of 4 238 (1.97×); of 8 196 (1.62×, the weights are re-read for the second tile and each token reads its own experts); of 16 197 (1.63×). *OLMoE Q4_0/Q6_K:* single-token 120 tok/s; batch of 1 140; of 2 201; of 4 227 (1.89×); of 8 157; of 16 179. OLMoE prefill of 64 tokens: Q8_0 112 tok/s one by one, 222 in chunks of 32 (2.0×); Q4_0 86 one by one, 184 to 194 in chunks (2.1× to 2.3×). Every sequence generated the same tokens as it generated alone in every batch size (the parity row passes). The MoE gain is smaller because the expert GEMVs are per `(item, expert)` pair and do not group tokens by expert, and the 8-vector tile re-reads the non-expert weights for a batch wider than 8. The CPU `bench --batch` shows 32 to 33 tok/s at B = 1 and 2 (it runs the slots sequentially, as designed).

**Serving adds latency, not bandwidth pressure.** Per streamed token the server does one JSON encode and one `write`, microseconds `[assumed]` (measured at M11), against a decode step of milliseconds. **Time to first token** is dominated by prefill: the single-sequence session runs it at decode speed (D6), about 6.7 s for 2,000 tokens at 300 tok/s; the server's scheduler prefills prompts in chunks beside other requests' decode tokens, and M13's measured chunked prefill is 8× faster on SmolLM2 for a chunk of 16. Prefix reuse (7.9) and chunked prefill (M13) are the two latency tools for chat clients that resend the conversation.

---

## 11. Risks and mitigations

| ID | Risk | Impact | Mitigation / tripwire |
| --- | --- | --- | --- |
| R1 | **Tokenizer mismatch is silent.** Output is plausible but wrong. ICU categories and llama.cpp's tables may disagree on rare codepoints. | High | Golden IDs, Unicode fuzz, a hand-written scanner. **A golden mismatch blocks M4.** At M3 every golden vector matched, and so did every Unicode scalar in five contexts. The one known difference is the Unicode version of the class table (7.3). |
| R2 | **Convention bugs** (C1 to C10): Q4_0 nibble order, RoPE pairing, dimension order, QK-norm width, renormalization. | High | One named test per ledger row; per-layer captures; fixtures derived from source. |
| R3 | **Parity expectations too strict.** llama.cpp quantizes activations (C11) and sums in a different order. | Medium | Rank- and tolerance-based criteria, calibrated at M4 and M5. Never promise bit-exact. **Calibrated at M4:** llama.cpp differs from itself by up to 1.07 logits across its own configurations (4.1b), and this engine differs from the reference configuration by at most 0.95 on the ten largest raw logits and by at most 0.58 on the distance between the leader and any of the other four candidates (mean 0.10 to 0.15). The tolerances are the measured noise floor, not values tuned until the tests pass. M5 compares the Metal model with the CPU oracle, where the noise floor is rounding, not llama.cpp's activation quantization. **Calibrated at M5:** the closest of 24,570 captures of the real model, over 90 positions, uses 0.088 of the allowance `1e-4 + 2e-4 · |ref| + 2e-5 · max|ref|`, and the worst kernel on random data uses 0.010 of 4e-5 + 8e-5 (7.8, layers 4 and 5). |
| R4 | **No reference runtime here.** Golden outputs need llama.cpp or an equivalent. | High | **Closed at M3:** D-2 was decided yes and llama.cpp 1.1.1 is installed (4.1b). `llama-tokenize` served M3; `llama-server` and `llama-debug` served M4 (4.1b). `llama-eval-callback` and `llama-cli` are installed too, for M7 (M5's per-layer comparison used the CPU oracle instead), but have not been tried yet `[assumed]`. If the tool is absent the tests skip, and the committed goldens still run. |
| R5 | **Test infrastructure differs between toolchains.** On the Command Line Tools XCTest is absent and Swift Testing needs a compiler flag; under Xcode neither applies. The toolchains also differ in compiler (6.4 against 6.4.2), SDK and Swift Testing version. | Low | `scripts/test.sh` handles both (4.1a). The earlier assumption that installing Xcode later would change nothing was checked on 2026-12-09: the same 86 tests pass on both, and the script needed no change. D15 runs both before each milestone commit, which also catches Xcode-only tooling creeping into the build. |
| R6 | **Runtime shader compile time** at startup. | Low–Medium | Measured at M0 for three trivial kernels: 443 ms for the first compile in a fresh process, 43 ms for unseen source text, 1 ms when cached. **Re-measured at M5 with the real set of 18 kernels (release build): 61 ms for the library and 2 ms for the pipelines in a fresh `metal-info` process, 20 ms and 0 ms for source text the system had not seen, 1 ms in `generate` and `bench`. Closed:** no mitigation is needed (lazy pipelines and `MTLBinaryArchive` stay unused). |
| R7 | **32-bit offsets** in kernels break above 4 GiB. | High | Verified that the GPU can address above 4 GiB `[local]`. Use `ulong` for byte offsets; sparse-file test (layer 1c). **At M5** the kernels do it and two GPU sparse-file tests hold them to it (layer 1c); a 32-bit offset planted in each Q8_0 kernel was caught by exactly that test. |
| R8 | **Page-in cost.** The first token of a cold 7 GB file is slow. | Low | Document; `--warmup` pre-touches pages. |
| R9 | **Swift 6 strict-concurrency friction** with Metal and Foundation types. | Low | Single-threaded engine, no global mutable state. The server (M11) adds threads; M13 keeps the model on one engine thread and connects connection threads through a mailbox (`EngineLoop`) of `@unchecked Sendable` `Ticket`s guarded by an `NSCondition`. Fallback: language mode 5 per target. Tripwire: more than a day lost to concurrency diagnostics. |
| R10 | **Scope creep** (architectures, quant types, tokenizers). | Medium | The section 2 matrix is the contract. No new architecture before M8 closes. |
| R11 | **CPU oracle too slow for OLMoE.** | Low | Row-parallel GEMV (deterministic); short golden prompts. |
| R12 | **Kernel speed far below the roofline.** | Low (v1) | Acceptable for v1; M9 owns it; report honestly. **Realized at M5:** SmolLM2 decodes at 250 to 290 tokens per second, about a tenth of the modeled ceiling of about 2,500 (section 10); `bench` prints both. |
| R13 | **Licensing.** The course is Apache-2.0; llama.cpp is MIT (per its Homebrew formula `[local]`). | Medium | Write original code; both projects are read for conventions only. Keep the upstream license header on any adapted snippet. Check each model's license; never redistribute weights. |
| R14 | **Upstream drift.** llama.cpp `master` moves. | Low | Conventions are dated 2026-12-09. Re-verify against the producing llama.cpp version when a model fails to match. |
| R15 | **HTTP parsing bugs** in hand-written code: request smuggling, unbounded reads, slow clients. | Medium | Hard limits and timeouts (7.11); conflicting `Content-Length` is rejected; byte-at-a-time parser tests; loopback bind by default. The docs say plainly that this is not a hardened server. |
| R16 | **Client incompatibility.** Real SDKs may rely on fields or framing the spec does not spell out. | Medium | Spec-derived required-field tests (layer 10); SDK smoke test and `llama-server` shape diff (layer 10c); explicit nulls. |
| R17 | **API drift.** The spec is at 2.3.0 and `Response` already has newly required fields. | Low–Medium | Pin the spec hash in Appendix C; re-read it at the start of M11 and M12; unknown request fields are ignored, so new SDK parameters do not break us. |
| R18 | **Stop-string and UTF-8 bugs** that corrupt streamed text. | Medium | One component (`StopMatcher`) plus the 7.3 assembler; property tests with random token boundaries. |
| R19 | **Long prompts block everyone.** Prefill ran at decode speed (D6) and one request was served at a time. | Medium (UX) | Prefix reuse; **M13 chunked prefill and continuous batching** interleave a long prompt's chunks with other requests' decode tokens; a queue beyond the slots still waits, and there is no `--max-waiting` 503 (connections are bounded at 64). |

---

## 12. Engineering conventions

These keep the code educational:

- **English only** for code comments, docs and commit messages (`AGENTS.md`).
- **One concept per file**, aiming under about 300 lines. Each file's header comment names the course lesson it follows and the llama.cpp behavior it must match.
- **Plain loops** in the CPU reference. No clever generics, no protocol hierarchies beyond `DecoderBackend`. A Metal kernel's CPU oracle has the same name with a `cpu` prefix.
- **Typed errors** with actionable messages (`GGUFError`, `TokenizerError`, `ModelError`). No `fatalError` and no `try!` in library code; validate at the trust boundary.
- **`unsafe` pointers only in `MappedFile`, the row decoders that read it, `CPUGEMV` (the output buffer that the GEMV workers share) and the Metal buffer views**, each marked with a comment explaining the invariant. A `precondition` guards an argument that only the library itself computes (the visible length passed to attention); anything that comes from a file or a caller is a typed error.
- **Every convention gets a name** (C1 to C15) used in comments and test names, so a failing test points at the ledger row.
- **Measure before optimizing**: each optimization records a prediction, a measurement and a verdict in `docs/guide/`.
- **Imports allow-list** (`Foundation`, `Metal`, and `Testing` in tests), enforced by `scripts/test.sh`.
- **Toolchains:** call Metal and profiling tools through `xcrun` and never by path (the Metal Toolchain is mounted at a path that changes, 4.1a); a step that needs an Xcode-only tool skips with a visible message (D15).
- **Honest labels** ([P047]): a CPU run is never called a Metal run; modeled numbers are never called measurements.
- **Server code never logs request or response bodies** unless `--log-bodies` is given, and it binds to loopback unless told otherwise.
- **Wire types are tested against the spec's required lists**, with nulls written explicitly (layer 10).

---

## 13. Open decisions

None of these block starting M0. Each has a default; flip any of them and the plan adjusts.

| # | Decision | Default | Cost of changing later |
| --- | --- | --- | --- |
| D-1 | Minimum macOS | **15** (matches the course; `bfloat` needs 14) | Low |
| D-2 | **Reference oracle:** install llama.cpp as a **dev-only** tool for golden outputs. The Homebrew formula `llama.cpp` (stable 1.1.1, MIT) was installed at the start of M3, and it ships `llama-tokenize`, `llama-cli`, `llama-eval-callback`, `llama-server` and more `[local]` (4.1b). | **Yes, done at M3.** It is not a build or runtime dependency. | Without it, M3, M4 and M7 lose their external check (R4). |
| D-3 | v1 quantization scope | **F32, F16, BF16, Q8_0**; Q4_0 and Q6_K at M9 | Low; M9 is additive |
| D-4 | Chat templates | **Hard-coded presets**, no Jinja | Low |
| D-5 | Code organization | **One library target** | Medium (splitting later needs `public` annotations) |
| D-6 | Swift language mode | **Swift 6** (the course's default); per-target fallback to 5 | Low |
| D-7 | Model delivery | `scripts/fetch-models.sh` with pinned SHA-256; `models/` git-ignored | Low |
| D-8 | CPU threading | Allow `concurrentPerform` in the CPU GEMV only | Low |
| D-9 | **Server and batching extensions** (M11 to M13): include them, scheduled after the M8 cut line | **Yes.** M11 needs only M6 (and M13 the M8/M9 MoE and quantized kernels), so it can move earlier. | Low: it adds a folder, three milestones and their CLI flags |
| D-10 | HTTP transport | **BSD sockets via Foundation**, one thread per connection | Medium: swapping it touches only `Socket` and the accept loop |
| D-11 | A request `model` that differs from the served id | **Serve anyway**; the response reports the real id. Alternative: 404 `model_not_found`. | Low |
| D-12 | Stateful Responses (`previous_response_id`, `GET /v1/responses/{id}`) | **Optional stretch** in M12; stateless first | Low |
| D-13 | The SDK smoke test needs Python and `pip install openai` in a throwaway venv | **Optional and dev-only** (`scripts/sdk-smoke/`); never a build dependency | None |
| D-14 | **Require Xcode and the Metal Toolchain?** | **No.** Both toolchains are supported (D15) and Xcode-only tools are optional. | Low. Saying yes would allow `.process` shaders and drop the Command Line Tools runs and the plugin-path logic, and it would end the README's promise that the Command Line Tools are enough. D3, D11, D15 and R5 would change. |

---

## 14. References

**Course** (read-only submodule, pinned): [Anatomy of One Token](../../vendors/inference-school/docs/ONE-TOKEN.md), [Curriculum](../../vendors/inference-school/docs/CURRICULUM.md), and the problems linked below.

**Upstream sources read on 2026-12-09** (`master` moves; see R14):

- ggml GGUF spec: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
- llama.cpp, `src/llama-model.cpp` (`llama_model_rope_type`), `src/llama-graph.cpp` (`build_moe_ffn`), `src/models/{olmoe,qwen3moe,qwen2moe,llama}.cpp`, `src/llama-vocab.cpp` (pre-tokenizer regexes), `src/unicode.cpp` (`unicode_regex_split`), `ggml/src/ggml-common.h` (block structs), `ggml/src/ggml-quants.c` (`dequantize_row_*`), `ggml/src/ggml-cpu/ggml-cpu.c` (`vec_dot_type`), `gguf-py/gguf/constants.py` (key and tensor names): <https://github.com/ggml-org/llama.cpp>
- For M3 the tokenizer files were read again at the commit that built the installed binaries, `1579b02545274244eb159d204218d8dfab37baf0` (section 4.1b): `src/llama-vocab.cpp` (the regex lists, `tokenizer_pre` names, the BPE session, special-token handling, `token_to_piece`), `src/unicode.cpp` and the generated `src/unicode-data.cpp` (the class table, whose SHA-256 is recorded in `Tests/SwiftInferTests/Fixtures/llama-unicode-classes.json`). They were read as text only.

**OpenAI API, HTTP and template sources read on 2026-12-09** (extension; section 4.5):

- OpenAI OpenAPI spec, `openapi.yaml`, version 2.3.0: <https://github.com/openai/openai-openapi>
- openai-python, `src/openai/_streaming.py` (SSE decoding): <https://github.com/openai/openai-python>
- llama.cpp server documentation, `tools/server/README.md`: <https://github.com/ggml-org/llama.cpp/tree/master/tools/server>
- RFC 9110, section 10.1.1, and RFC 9112, sections 6 and 7: <https://www.rfc-editor.org/rfc/rfc9110> and <https://www.rfc-editor.org/rfc/rfc9112>
- Chat templates: `tokenizer_config.json` of `HuggingFaceTB/SmolLM2-135M-Instruct` and `allenai/OLMoE-1B-7B-0924-Instruct` on Hugging Face.

[P000]: ../../vendors/inference-school/Problems/000-start-here/README.md
[P001]: ../../vendors/inference-school/Problems/001-vector-dot/README.md
[P002]: ../../vendors/inference-school/Problems/002-tensor-storage-and-strides/README.md
[P004]: ../../vendors/inference-school/Problems/004-matrix-vector-multiplication/README.md
[P005]: ../../vendors/inference-school/Problems/005-matrix-matrix-multiplication/README.md
[P006]: ../../vendors/inference-school/Problems/006-roofline-measurement/README.md
[P008]: ../../vendors/inference-school/Problems/008-swiglu-feed-forward/README.md
[P009]: ../../vendors/inference-school/Problems/009-stable-softmax/README.md
[P010]: ../../vendors/inference-school/Problems/010-rmsnorm/README.md
[P011]: ../../vendors/inference-school/Problems/011-residual-stream-precision/README.md
[P012]: ../../vendors/inference-school/Problems/012-fused-rmsnorm-gemv/README.md
[P013]: ../../vendors/inference-school/Problems/013-embedding-lookup/README.md
[P015]: ../../vendors/inference-school/Problems/015-rope/README.md
[P016]: ../../vendors/inference-school/Problems/016-causal-attention/README.md
[P018]: ../../vendors/inference-school/Problems/018-mha-mqa-gqa/README.md
[P019]: ../../vendors/inference-school/Problems/019-online-attention/README.md
[P022]: ../../vendors/inference-school/Problems/022-preallocate-and-append-kv/README.md
[P023]: ../../vendors/inference-school/Problems/023-cached-single-token-attention/README.md
[P024]: ../../vendors/inference-school/Problems/024-kv-layout-shootout/README.md
[P025]: ../../vendors/inference-school/Problems/025-shared-kv-heads/README.md
[P028]: ../../vendors/inference-school/Problems/028-quantized-kv-cache/README.md
[P029]: ../../vendors/inference-school/Problems/029-symmetric-int8-quantization/README.md
[P031]: ../../vendors/inference-school/Problems/031-pack-unpack-int4/README.md
[P034]: ../../vendors/inference-school/Problems/034-quantization-error-propagation/README.md
[P035]: ../../vendors/inference-school/Problems/035-decoder-transformer-block/README.md
[P036]: ../../vendors/inference-school/Problems/036-model-weight-format/README.md
[P037]: ../../vendors/inference-school/Problems/037-byte-bpe-tokenization/README.md
[P038]: ../../vendors/inference-school/Problems/038-logits-and-sampling/README.md
[P039]: ../../vendors/inference-school/Problems/039-prompt-prefill/README.md
[P040]: ../../vendors/inference-school/Problems/040-autoregressive-decode/README.md
[P041]: ../../vendors/inference-school/Problems/041-buffer-reuse-and-memory-planning/README.md
[P042]: ../../vendors/inference-school/Problems/042-checkpoint-parity-and-first-divergence/README.md
[P043]: ../../vendors/inference-school/Problems/043-fused-qkv/README.md
[P044]: ../../vendors/inference-school/Problems/044-prefill-decode-profiling/README.md
[P045]: ../../vendors/inference-school/Problems/045-batch-scheduling/README.md
[P046]: ../../vendors/inference-school/Problems/046-speculative-decoding/README.md
[P047]: ../../vendors/inference-school/Problems/047-capstone-inference-engine/README.md

---

## Appendix A: pinned artifacts and known-answer values

Files verified on 2026-12-09. Hugging Face repositories can be re-uploaded, so `scripts/fetch-models.sh` must verify SHA-256 before any test relies on a known answer.

| File | Repo revision | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `SmolLM2-135M-Instruct-Q8_0.gguf` (`bartowski/SmolLM2-135M-Instruct-GGUF`) | `09816acd5d99df7be770d85ea30822623dab342c` | 144,811,360 | `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| `olmoe-1b-7b-0924-instruct-q8_0.gguf` (`allenai/OLMoE-1B-7B-0924-Instruct-GGUF`) | `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080` | 7,359,943,136 | `d089e8b12dee00764c1783f6c557a2ddd1f680ffb0d22b44ad28ef25f8909c66` |
| `olmoe-1b-7b-0924-instruct-q4_0.gguf` (same repo) | `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080` | 3,928,037,856 | `361e8d83f0820e50d0ed1a13b10586ed9f476d99dcaf6aafd14f07e11840b22b` |

Download URLs follow `https://huggingface.co/<repo>/resolve/<revision>/<file>`; pinning the revision makes the URL immutable.

**Header-only copies.** `scripts/fetch-models.sh headers olmoe-q8 olmoe-q4` fetches the first 2,097,152 bytes of each OLMoE file (its header and tensor directory end before byte 1,782,240) and makes a sparse file of the true size. The prefixes hash to the values below `[local]`, computed on 2026-12-09 from our own range request at the pinned revision. That is trust on first use, anchored by the immutable revision URL and cross-checked by the known answers in the next table.

| File | SHA-256 of its first 2,097,152 bytes |
| --- | --- |
| `olmoe-1b-7b-0924-instruct-q8_0.gguf` | `f90404c57bfda9b3f1c504e984c2de235fad5bdd6a84f088746642d6ae309384` |
| `olmoe-1b-7b-0924-instruct-q4_0.gguf` | `e3390431bc1ca6cdd42af75d9c6bb63d401bf0c384fc9fe5ee187faa11f608a4` |

**Known answers for M1 tests** (exact; `GGUF version 3`, `general.alignment` absent so 32):

| | SmolLM2 Q8_0 | OLMoE Q8_0 | OLMoE Q4_0 |
| --- | --- | --- | --- |
| Tensor count | 272 | 195 | 195 |
| Metadata key count | 37 | 38 | 38 |
| Tensor-info section ends at byte | 1,785,944 | 1,782,235 | 1,782,235 |
| Data section starts at byte | 1,785,952 | 1,782,240 | 1,782,240 |
| Type histogram | F32 61, Q8_0 211 | F32 81, Q8_0 114 | F32 81, Q4_0 113, Q6_K 1 |
| Last tensor (`output_norm.weight`) offset | 143,023,104 | 7,358,152,704 | 3,926,247,424 |
| `token_embd.weight` | dims `[576, 49152]`, Q8_0, offset 0 | dims `[2048, 50304]`, Q8_0, offset 0 | dims `[2048, 50304]`, Q4_0, offset 0 |
| Selected tensor | `blk.0.attn_k.weight` dims `[576, 192]` | `blk.0.ffn_gate_exps.weight` dims `[2048, 1024, 64]`, offset 252,076,032 | `output.weight` dims `[2048, 50304]`, Q6_K |
| `output.weight` | **absent** | present, Q8_0 | present, **Q6_K** |

**Known answers for M3 tests** `[local]`: read from the metadata of the two Q8_0 files and checked against `llama-tokenize`, build 12977 (section 4.1b). The OLMoE Q4_0 file was not tokenized.

| | SmolLM2 Q8_0 | OLMoE Q8_0 |
| --- | --- | --- |
| `tokenizer.ggml.model`, `tokenizer.ggml.pre` | `gpt2`, `smollm` | `gpt2`, `olmo` |
| Tokens, distinct merge pairs | 49,152, 48,900 | 50,304, 50,009 |
| Token types | normal 49,135; control 17 (IDs 0 to 16) | normal 50,252; control 3; user-defined 26; unused 23 |
| BOS, EOS (add BOS, add EOS) | 1 `<\|im_start\|>`, 2 `<\|im_end\|>` (no, no) | 50279 `<\|endoftext\|>` for both (no, no) |
| Bytes with no token | 21: 0x04 0x06 0x13 0x14 0x16 0x1D 0xC0 0xC1 0xF1 0xF2 0xF5 to 0xFF | 13: 0xC0 0xC1 0xF5 to 0xFF |
| `Hello`, `Ġworld` (` world`) | 19556, 905 | 12092, 1533 |

**Known answers for M4 tests** `[local]`: the configuration read from the SmolLM2 file (it agrees with section 4.2), and the golden generations of `Tests/SwiftInferTests/Fixtures/generation-goldens.json`, made on 2026-12-10 with llama.cpp build 12977 on the CPU backend with an F32 KV cache and no flash attention (section 4.1b).

| | SmolLM2 Q8_0 |
| --- | --- |
| Blocks, width, feed-forward, context | 30, 576, 1,536, 8,192 |
| Heads, KV heads, head dimension | 9, 3, 64 |
| RoPE | base 100,000, 64 rotated features, adjacent pairs (`llama`) |
| RMS epsilon | 1e-5 |
| Output head | tied: no `output.weight`; all 272 tensors are used |
| KV cache | 46,080 bytes per position (45 KiB), 180 MiB at 4,096 positions |

| Prompt | Prompt IDs | Greedy continuation (IDs) | Ends |
| --- | --- | --- | --- |
| `Once upon a time` | 6403, 1980, 253, 655 | 28, 339, 436, 253, 1805, 555, 28, 253, … (32) | length |
| `The capital of France is` | 504, 3575, 282, 4649, 314 | 7042, 30, 7042, 314, 260, 3995, 2240, 281, … (32) | length |
| `def fibonacci(n):` and a newline and four spaces | 1604, 3987, 46477, 24, 94, 727, … (7) | 3987, 46477, 24, 94, 25, 446, 3987, 46477, … (32) | length |
| a chat turn: the default system message, then "What is the capital of France?" | 1, 9690, 198, 2683, 359, 253, … (37) | 504, 3575, 282, 4649, 314, 7042, 30 (`The capital of France is Paris.`), then 2 | EOS after 7 |

## Appendix B: tensor name map (supported architectures) `[header]`

| Role | GGUF name (`blk.N.` prefix for per-layer) | Dims as stored | Type seen |
| --- | --- | --- | --- |
| Token embedding | `token_embd.weight` | `[n_embd, n_vocab]` | quantized |
| Final norm | `output_norm.weight` | `[n_embd]` | F32 |
| LM head (optional) | `output.weight` | `[n_embd, n_vocab]` | quantized |
| Attention norm | `blk.N.attn_norm.weight` | `[n_embd]` | F32 |
| Q, K, V | `blk.N.attn_q.weight`, `attn_k.weight`, `attn_v.weight` | `[n_embd, n_head·dh]`, `[n_embd, n_kv·dh]`, same | quantized |
| Attention output | `blk.N.attn_output.weight` | `[n_head·dh, n_embd]` | quantized |
| QK-norm (`olmoe`) | `blk.N.attn_q_norm.weight`, `attn_k_norm.weight` | `[n_embd]` | F32 |
| FFN norm | `blk.N.ffn_norm.weight` | `[n_embd]` | F32 |
| Dense FFN | `blk.N.ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight` | `[n_embd, n_ff]`, same, `[n_ff, n_embd]` | quantized |
| MoE router | `blk.N.ffn_gate_inp.weight` | `[n_embd, n_expert]` | **F32** |
| MoE experts | `blk.N.ffn_gate_exps.weight`, `ffn_up_exps.weight`, `ffn_down_exps.weight` | `[n_embd, n_ff, n_expert]`, same, `[n_ff, n_embd, n_expert]` | quantized |

## Appendix C: OpenAI wire examples

**Spec snapshot.** `openapi.yaml` from <https://github.com/openai/openai-openapi> (`master`), spec version **2.3.0**, 4,454,980 bytes, SHA-256 `8e809de2c6ade424829eb6cd6e042b2efb60d09dff55e6b34a56c771a6cc35b0`, fetched 2026-12-09. The file moves: M11 and M12 re-fetch it, compare the hash, and re-read the required lists of section 4.5 if it changed (R17).

**What was checked.** Every JSON object below, and a few siblings (27 objects in all), was validated against its schema in that file by a throwaway standard-library script that resolves `$ref`, `allOf`, `oneOf` and `anyOf` and checks types, enums and required fields. All 27 passed. Twelve negative controls, each deleting one required field, were all rejected, so the checker can fail `[local]`. The check also caught a mistake in an earlier draft of this document: a stream choice does **not** require `finish_reason` (W3). M11 turns the required lists into Swift tests (layer 10). All examples use the model id `smollm2-135m-instruct-q8_0`.

### C.1 Chat Completions

Request:

```json
{
  "model": "smollm2-135m-instruct-q8_0",
  "messages": [
    {"role": "system", "content": "Answer in one short sentence."},
    {"role": "user", "content": "Name a primary color."}
  ],
  "max_completion_tokens": 32,
  "temperature": 0,
  "stop": ["\n\n"],
  "stream": false
}
```

Response:

```json
{
  "id": "chatcmpl-9f2c1a7e5b3d4c08",
  "object": "chat.completion",
  "created": 1796817600,
  "model": "smollm2-135m-instruct-q8_0",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Red is a primary color.", "refusal": null},
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 38,
    "completion_tokens": 7,
    "total_tokens": 45,
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

Streaming, as sent on the wire, for a request with `"stream": true` and `"stream_options": {"include_usage": true}`. The usage chunk exists only with `include_usage`, and there is one content chunk per text piece (one is shown):

```text
data: {"id":"chatcmpl-9f2c1a7e5b3d4c08","object":"chat.completion.chunk","created":1796817600,"model":"smollm2-135m-instruct-q8_0","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-9f2c1a7e5b3d4c08","object":"chat.completion.chunk","created":1796817600,"model":"smollm2-135m-instruct-q8_0","choices":[{"index":0,"delta":{"content":"Red"},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-9f2c1a7e5b3d4c08","object":"chat.completion.chunk","created":1796817600,"model":"smollm2-135m-instruct-q8_0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":null}

data: {"id":"chatcmpl-9f2c1a7e5b3d4c08","object":"chat.completion.chunk","created":1796817600,"model":"smollm2-135m-instruct-q8_0","choices":[],"usage":{"prompt_tokens":38,"completion_tokens":7,"total_tokens":45}}

data: [DONE]
```

### C.2 Responses

Requests, string form and item form:

```json
{"model": "smollm2-135m-instruct-q8_0", "instructions": "Answer in one short sentence.", "input": "Name a primary color.", "max_output_tokens": 32, "temperature": 0, "stream": false}
```

```json
{
  "model": "smollm2-135m-instruct-q8_0",
  "input": [
    {"role": "user", "content": "Name a primary color."},
    {"role": "assistant", "content": "Red is a primary color."},
    {"role": "user", "content": [{"type": "input_text", "text": "And another?"}]}
  ]
}
```

Response for the first request:

```json
{
  "id": "resp_3a7d19c2e84b4f61",
  "object": "response",
  "created_at": 1796817600,
  "status": "completed",
  "completed_at": 1796817601,
  "error": null,
  "incomplete_details": null,
  "instructions": "Answer in one short sentence.",
  "max_output_tokens": 32,
  "model": "smollm2-135m-instruct-q8_0",
  "output": [
    {
      "id": "msg_c41e0b9d7a2f4835",
      "type": "message",
      "status": "completed",
      "role": "assistant",
      "content": [{"type": "output_text", "text": "Red is a primary color.", "annotations": [], "logprobs": []}]
    }
  ],
  "parallel_tool_calls": true,
  "previous_response_id": null,
  "temperature": 0,
  "top_p": 1,
  "tool_choice": "auto",
  "tools": [],
  "metadata": {},
  "usage": {
    "input_tokens": 38,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 45
  },
  "access_programs": null
}
```

On the token limit the status is `incomplete` with `incomplete_details: {"reason": "max_output_tokens"}` and the last event is `response.incomplete`. On an engine failure the response has `status: "failed"` and `error: {"code": "server_error", "message": "..."}`, and the last event is `response.failed`.

Streaming, as sent on the wire. Events 0, 1 and 9 embed the full response object, written here as `<response ...>`: the object above, with `status: "in_progress"`, `completed_at: null`, `output: []` and `usage: null` for events 0 and 1.

```text
event: response.created
data: {"type":"response.created","sequence_number":0,"response":<response, in progress>}

event: response.in_progress
data: {"type":"response.in_progress","sequence_number":1,"response":<response, in progress>}

event: response.output_item.added
data: {"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg_c41e0b9d7a2f4835","type":"message","status":"in_progress","role":"assistant","content":[]}}

event: response.content_part.added
data: {"type":"response.content_part.added","sequence_number":3,"item_id":"msg_c41e0b9d7a2f4835","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":4,"item_id":"msg_c41e0b9d7a2f4835","output_index":0,"content_index":0,"delta":"Red","logprobs":[]}

event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":5,"item_id":"msg_c41e0b9d7a2f4835","output_index":0,"content_index":0,"delta":" is a primary color.","logprobs":[]}

event: response.output_text.done
data: {"type":"response.output_text.done","sequence_number":6,"item_id":"msg_c41e0b9d7a2f4835","output_index":0,"content_index":0,"text":"Red is a primary color.","logprobs":[]}

event: response.content_part.done
data: {"type":"response.content_part.done","sequence_number":7,"item_id":"msg_c41e0b9d7a2f4835","output_index":0,"content_index":0,"part":{"type":"output_text","text":"Red is a primary color.","annotations":[],"logprobs":[]}}

event: response.output_item.done
data: {"type":"response.output_item.done","sequence_number":8,"output_index":0,"item":{"id":"msg_c41e0b9d7a2f4835","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Red is a primary color.","annotations":[],"logprobs":[]}]}}

event: response.completed
data: {"type":"response.completed","sequence_number":9,"response":<response, completed>}
```

### C.3 Models and errors

```json
{"object": "list", "data": [{"id": "smollm2-135m-instruct-q8_0", "object": "model", "created": 1796774400, "owned_by": "swiftinfer"}]}
```

```json
{
  "error": {
    "message": "Unsupported parameter: 'tools'. This server does not implement tool calling.",
    "type": "invalid_request_error",
    "param": "tools",
    "code": "unsupported_parameter"
  }
}
```

## Revision history

| Revision | Date | Change |
| --- | --- | --- |
| 16 | 2026-12-15 | M14 results. `swiftinfer repl`: an ollama-like interactive REPL with token-by-token streamed replies, `"""` multiline input, `/help` `/show` `/set` `/clear` `/bye` commands, `--system`, prompts and statistics on stderr (prompts only on a terminal), and `ChatConversation` streaming/system support. Tests 565 in 59 suites (5 new). Guide 13; sections 2, 7.10, 7.13, 8, 9 and this history describe what was built. The M8 cut line and five acceptance items are unchanged. |
| 1 | 2026-12-09 | Initial plan, M0 to M10. |
| 2 | 2026-12-09 | Added the OpenAI-compatible server (M11, M12; sections 2, 4.5, 7.11, D12 to D14, layer 10 in section 8, R15 to R19, D-9 to D-13, Appendix C) after the question whether Chat Completions and Responses endpoints were planned (they were not). Moved the `chat` REPL and multi-turn presets from M10 to M6, where prefix reuse already needed them. Changed C14 so that user text never parses as special tokens. The M8 cut line and the five acceptance items are unchanged. |
| 3 | 2026-12-09 | M1 results. Moved `GGMLType` from M2 to M1 (byte counts need it). Split layer 1c: CPU at M1, GPU at M5. Recorded two header facts the plan lacked: OLMoE has no `rope.dimension_count`, and the Q4_0 file has 38 keys with its directory ending at byte 1,782,235. Added `fetch-models.sh headers` and the pinned prefix hashes (Appendix A). The M8 cut line and the five acceptance items are unchanged. |
| 4 | 2026-12-09 | M2 results. Replaced the Q8_0 exit bound "half a quantization step" by the honest `d/2 + 127·|d − d16|`, with a block that exceeds half a step. Recorded the P034 argmax erratum. Confirmed the Q4_0 layout (C4) and the Q8_0 format (C3) on real data. `inspect` warns about formats without a decoder. Section 7.2 and verification layer 2 now describe what was built. The M8 cut line and the five acceptance items are unchanged. |
| 5 | 2026-12-09 | Xcode 27.2 and the Metal Toolchain were installed during M2. New section 4.1a records what was verified: both toolchains pass the full suite; the offline compiler builds our shaders; SwiftPM's `.process` works under Xcode and fails on the Command Line Tools; Metal shader validation catches an out-of-bounds write but reports it only through its output; `xctrace` records and exports a Metal System Trace from a terminal. Decisions: D3 kept, D11 reworded, **D15 added** (two supported toolchains), **D-14 added** (Xcode is not required). R5 corrected. M5 gains a shader lint and a validation gate (layers 4b and 4c), M9 an optional trace cross-check. The M8 cut line and the five acceptance items are unchanged. |
| 6 | 2026-12-09 | M3 results. llama.cpp 1.1.1 was installed, which settles D-2 and closes R4 (new section 4.1b). The special-token rule was verified against its source and its binary: `parseSpecial: false` still matches user-defined tokens, which **refines C14** (a preset inserts control tokens by ID). The pre-tokenizer is a hand-written scanner over scalars, not `NSRegularExpression` (7.3), and only `olmo` and `smollm` are accepted. New facts: SmolLM2 has no token for 21 byte values (`MissingBytePolicy`), and Swift's Unicode data (17.0) differs from llama.cpp's table (15.1) on 9,039 scalars, recorded as a known limitation with an example. Sections 4.1, 6.1, 7.3, 7.10, 8, R1, R4, D-2, the references and Appendix A describe what was built. The M8 cut line and the five acceptance items are unchanged. |
| 15 | 2026-12-15 | M13 results. Continuous batching: a batch backend contract and KV cache slots, 24 batch kernels (one command buffer, function-constant GEMV tiles of 1/2/4/8, bit-identical rows), CPUBatchModel oracle, BatchScheduler (prefix reuse across slots, decode tokens before prefill chunks, retry isolation), EngineLoop/Ticket mailbox and concurrent server with `--slots`/`--batch-tokens`/`--prefill-chunk`, `bench --batch` with parity and chunked prefill. Tests 560 in 58 suites; 84 kernel checks; 19 twins / 22 reports; shader lint 52 kernels / 1,575 lines. Measured SmolLM2 batch of 4 1,165 tok/s (3.24×), prefill in chunks of 32 9.9×, OLMoE batch of 4 238 (Q8_0) / 227 (Q4_0) tok/s, all parity PASS. Guide 12; sections 2, 6, 7.6 to 7.12, 8, 9, 10, R9/R19 and this history describe what was built. The M8 cut line and five acceptance items are unchanged. |
| 14 | 2026-12-10 | M12 results. `POST /v1/responses`, stateless: string and item input, instructions, the fifteen required Response fields with explicit nulls, the nine-event stream with contiguous sequence numbers, `incomplete` on the token limit, and a 400 for `previous_response_id`. The official SDK's `responses.create` passes streamed and not. Tests 481 in 50 suites together with M11. Guide 11. The server remains a local development tool, not a hardened service. |
| 13 | 2026-12-10 | M11 results. The OpenAI-compatible HTTP server: Foundation does not expose sockets, so `Server/` imports Darwin; incremental HTTP parser with smuggling guards, one thread per connection, `EngineHost` behind a lock, optional bearer key, `GET /v1/models`, `POST /v1/chat/completions` JSON and SSE, `StopMatcher`, `--max-body`, 503 when busy, one log line per request. `curl` on both backends and the official Python SDK's `chat.completions` and `models.list` pass. Tests 481 in 50 suites (14 new). Guides 10 and 11, README, revision 13; the server is the plan's extension after the M8 cut line. |
| 12 | 2026-12-10 | M10 results. README as a fresh-clone walkthrough, `docs/CAPSTONE.md` as the report with explicit limitations, guide chapters 00 to 09. The walkthrough was run from a fresh clone: verified download, 17.9 s build, byte-identical CPU and Metal text, 40 kernel checks, 467 tests / 48 suites with only large-model skips. Documentation only; no code changed. The M11/M12 server remains the extension and is not built. |
| 11 | 2026-12-10 | M9 results. Q4_0 and Q6_K: a CPU Q6_K decoder, Q4_0 embedding/GEMV/expert kernels, a Q6_K head kernel, the 3.66 GiB OLMoE Q4_0 file on both backends, 40 kernel checks. GEMV vectorization: the model decodes at 330 (SmolLM2), 117.5 (OLMoE Q8_0) and 119.9 (OLMoE Q4_0) tokens/s, but the isolated GEMV reaches 34 to 37% of the probe, not the 70% target. Tests 467 in 48 suites. Optional F16 KV, fused kernels, batched prefill and the extra formats were not built. Sections 7.2, 7.8, 8, 10, the tree, the CLI and this history describe what was built. |
| 10 | 2026-12-10 | M8 results. OLMoE on Metal: the router, the indirect expert GEMVs and the combine kernel, whole-vector QK-norm through `rmsnorm`, NEOX RoPE, capture parity with exact ids, 32 greedy tokens equal to the CPU's, and 83.8 tokens/s (29% of the 287 ceiling; the 100 hypothesis is falsified). 36 kernel checks, 14 twins, 17 validation reports. Tests 474 in 47 suites. Sections 7.7, 7.8, 8 (layers 7 and 8), 10, the tree and this history describe what was built. The M8 cut line is met; the five acceptance items are unchanged. |
| 9 | 2026-12-10 | M7 results. `olmoe` on the CPU: whole-vector QK-norm, NEOX RoPE, a F32 router, top-k experts through 3-D slabs, `--trace-moe`, and validation against llama.cpp on the real 7.36 GB file (top three logits in order, eight greedy tokens exact). Tests 471 in 47 suites; about 7 tokens per second, not the plan's one. `fetch-models.sh` now uses HTTP/1.1 with a low-speed abort and resumes. Sections 7.4, 7.5, 7.7, 7.10, 8 (layers 7 and 8), 10, the tree and this history describe what was built. The M8 cut line and the five acceptance items are unchanged. |
| 8 | 2026-12-10 | M6 results. Prefix reuse, the `chat` REPL with hard-coded presets checked against jinja2, the no-cache ablation and its per-step timing table, the head-major against token-major measurement, and modeled cache-read accounting. Tests 461 in 45 suites. Sections 7.3, 7.6, 7.9, 7.10, 8 (layers 3b, 6, 9), the tree, the CLI list and this history describe what was built. The M8 cut line and the five acceptance items are unchanged. |
| 7 | 2026-12-10 | M5 results. The Metal dense backend runs SmolLM2 Q8_0 at 250 to 290 tokens per second, about a tenth of the modeled ceiling, which falsifies the 300 tok/s hypothesis; `bench` reports measured and modeled figures side by side. 483 dispatches and one command buffer per token, 273 named captures per token, 29 kernel checks, and a validation gate whose 11 twins produce 13 reports and no report from a real kernel. bf16 kernels and host-sized attention threadgroup memory are recorded as deviations. Sections 7.5, 7.8, 8 (layers 1c, 4, 4b, 4c, 5 and 9), 10, R3, R6, R7, R12, the tree and the CLI list describe what was built. The M8 cut line and the five acceptance items are unchanged. |
