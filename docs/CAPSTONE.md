# Capstone report: an inference engine in Swift and Metal

This is the end-of-project report for SwiftInfer, in the spirit of the course's capstone ([P047]): what was built, how it was shown to work, what it measured, and what it does not do. The plan and its milestone-by-milestone results are in [`docs/plans/initiative.md`](plans/initiative.md); the chapters in [`docs/guide/`](guide/) trace one token through the code.

**Status:** M0 to M14 of the plan are done, including the OpenAI-compatible HTTP server extension, continuous batching and the streaming interactive REPL. It is a local development server, not a hardened service. The evaluation criteria of section 1 of the plan are met: SmolLM2 Q8_0 and OLMoE-1B-7B Q8_0 run end to end on Metal from a fresh clone and produce coherent text; the KV cache is on by default and measured; MoE routing is observable and exact against the CPU; there are no dependencies; every kernel, single-token or batch, has a CPU oracle and a parity test.

## 1. What was built

| Component | What it is | Where |
| --- | --- | --- |
| GGUF reader | v3 little-endian, validated before use, mmap, 64-bit offsets; a corruption matrix and real-file known answers | `Sources/SwiftInfer/GGUF/` |
| Tensor formats | F32, F16, BF16, Q8_0, Q4_0, Q6_K; CPU decode and dot in Double; byte-exact fixtures and honest error bounds | `Formats/` |
| Tokenizer | Byte-level BPE, byte-to-unicode map, `olmo`/`smollm` pre-tokenizers, special tokens, streaming decode | `Tokenizer/` |
| CPU oracle | Dense `llama` and MoE `olmoe` blocks, QK-norm, NEOX RoPE, cache, expert slabs, routing | `CPU/`, `Model/`, `KV/` |
| Metal backend | 52 runtime-compiled kernels (28 single-token, 24 batch), one command buffer per forward pass, indirect expert GEMVs, captures | `Metal/`, `Shaders/` |
| Session and commands | Prefill/decode, sampling, prefix reuse, `chat`, `generate`, `bench`, ablation, `roofline`, `check`, `inspect`, `tokenize` | `Session/`, `SwiftInferCLI/` |
| Verification tools | Kernel parity, model capture parity, validation twins and the gate, shader lint, golden generators | `Metal/`, `Tests/`, `scripts/` |
| HTTP server | BSD sockets, incremental HTTP/1.1 parser, SSE, Chat Completions and Responses, parameter policy, one engine thread and a mailbox | `Server/`, `scripts/sdk-smoke/` |
| Continuous batching | KV cache slots, a batch contract, 24 batch kernels with bit-identical rows, `CPUBatchModel` oracle, `BatchScheduler` with prefill chunks and retries, `EngineLoop`, `bench --batch` | `KV/`, `CPU/`, `Metal/`, `Session/`, `Server/`, `Shaders/` |
| Streaming REPL | Interactive, ollama-like loop; token-by-token output through the session callback, slash commands, `"""` multiline input, optional system message | `Session/ReplReport.swift`, `Session/ChatSession.swift`, `SwiftInferCLI/` |

No package dependencies: Foundation and Metal only. `scripts/check-imports.sh` fails on anything else.

## 2. How it was shown to work

Each milestone layered its evidence; a higher layer does not replace a lower one.

1. **GGUF parsing:** a hand-assembled file, 52 corruption cases that reach every `GGUFError`, truncation at every byte, a byte-by-byte header sweep, sparse tensors above 4 GiB, and the pinned files' known answers.
2. **Formats:** byte-exact fixtures, round trips against stated bounds, real-file identity checks, and a Q4_0/Q8_0 cross-check on the same OLMoE token.
3. **Tokenizer:** 147 golden texts per model, live `llama-tokenize` comparisons on random, special-token and very long texts, and an opt-in sweep of every Unicode scalar in five contexts (0 differences on the final code). One known limitation: Swift's Unicode data is 17.0 and llama.cpp's table is 15.1, which changes 93 SmolLM2 texts out of 198,858 probed and none for OLMoE.
4. **Kernels:** every kernel against its CPU function on random and ragged shapes; hand-computed cases for the scale of attention, a stable softmax, RMSNorm's epsilon, both RoPE pairings and a Q8_0 block. The worst error is 4.77e-7, and the worst use of the standard allowance is 1.0%.
5. **Whole model, GPU against CPU:** named captures of every layer in computation order. The first divergence names the first wrong kernel; the rest is infected by it. SmolLM2: 24,570 captures of 90 positions, the closest 0.088 of the allowance.
6. **KV cache:** cached logits against a full recompute and against an independent Double transformer, on 14 tiny models and on SmolLM2 (worst 1.05e-5); a warm prefill is bit-identical to a cold one.
7. **MoE:** a hand-checked routing rule, three tiny MoE models against the independent Double reference, expert slabs against the tensor's bytes, and exact top-k ids with weights within 1e-5 on the GPU.
8. **Against llama.cpp:** committed goldens for SmolLM2 and OLMoE, compared by rank and by the gap from the leader against llama.cpp's **measured own noise floor**, never by promised bit equality. SmolLM2's greedy continuations equal llama.cpp's; OLMoE's top three and its eight greedy tokens do, and the gaps differ by at most 0.087 and 0.173 logits against a 0.229/0.518 noise floor.
9. **Smoke and the honest report:** `generate` and `chat` produce coherent text; `repl` streams each reply token by token, with the pieces concatenated equal to the buffered reply, commands and multiline input handled, and only replies on standard output; `bench` prints a parity row against the CPU and labels every figure measured or modeled; `roofline` reports what the kernel achieves against the probe.
10. **Batching:** every row of every batch equals the single-token step's logits **bit for bit** on the GPU (dense, quantized, GQA/MQA/tied/partial RoPE, MoE; tiny models and SmolLM2/OLMoE Q8_0/Q4_0; batches of 1 to 24 across every GEMV tile), and equals `GenerationSession`'s tokens, text, finish reason and counts through the scheduler on random concurrent workloads, with early-stopped readers, cancellation, failure isolation and concurrent server requests. `bench --batch`'s parity row passes at every batch size.

**Metal validation.** A kernel that goes out of bounds usually completes without an error. `scripts/test.sh --validate` runs the Metal tests under API and shader validation, and a gate scans the log. It fails when a deliberate out-of-bounds **twin** is not reported, when a report names a real kernel, when validation banners are missing, or when too few twins run. There are 19 twins; the last run reported **22 violations, all from twins, none from a real kernel**.

**Tests.** The full suite is **565 tests in 59 suites**, green on both supported toolchains (Xcode 27.2, Swift 6.4.2, and the Command Line Tools, Swift 6.4), with the library and tests built with warnings as errors. The suite is about 50 seconds on this machine with all three model files present (the real SmolLM2/OLMoE batch suites dominate); `scripts/check-shaders.sh` compiles 52 kernels / 1,575 lines with `-Wall -Wextra -Werror`; `swiftinfer check` runs 84 kernel checks (40 single-token + 44 batch).

**Planted bugs.** The milestones record the deliberate faults: 63 in the tokenizer, 131 in the CPU model (125 caught by a named failure, 5 by a crash, 1 equivalent), 23 in the formats, and 2 in the Metal offsets. The point is the same each time: a test that has never failed has not been shown to work.

## 3. Measurements

Release builds, Apple M2 Max, macOS 26.6.2, the machine not idle; every number is measured unless labeled modeled. The modeled ceilings use the **measured streaming-read probe** and the **modeled bytes** computed from the tensor sizes in the file.

### 3.1 Decode

| Model | Backend | Decode | Per token | GPU busy | Modeled bytes/token | Ceiling | Share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 Q8_0 | CPU | 30.3 tok/s | 33 ms | — | 143.0 MB | — | — |
| SmolLM2 Q8_0 | Metal | **330 tok/s** | 3.03 ms | 2.67 ms | 143.0 MB | 2,557 | 13% |
| OLMoE Q8_0 | CPU | 7.3 tok/s | 137 ms | — | 1,259.2 MB | — | — |
| OLMoE Q8_0 | Metal | **117.5 tok/s** | 8.51 ms | 8.04 ms | 1,259.2 MB | 292 | 40% |
| OLMoE Q4_0/Q6_K | CPU | 6.5 tok/s | 154 ms | — | 697.4 MB | — | — |
| OLMoE Q4_0/Q6_K | Metal | **119.9 tok/s** | 8.34 ms | 8.04 ms | 697.4 MB | 527 | 23% |

In the single-sequence CLI session prefill runs at decode speed (plan D6: the prompt is the decode loop), so a long prompt costs its tokens at the decode rate. Prefix reuse (M6) hides this for chat: the second turn of the sample conversation reused 60 of its 76 prompt tokens and its prefill fell from 1.22 s to 0.52 s. The server's batch scheduler and `bench --batch` instead prefill in chunks (3.6 below): SmolLM2's 128-token prompt drops from 389 ms one token per pass to 48.7 ms in chunks of 16 (8.0×), and 39.2 ms in chunks of 32 (9.9×), with bit-identical last logits.

### 3.2 The GEMV roofline, and a target that was missed

`swiftinfer roofline` isolates one large GEMV in one command buffer. Predictions were recorded before each change (plan M9a, [P006]).

| Change | Prediction | Measured (Q8_0, 49,152 × 576) |
| --- | --- | --- |
| scalar, one weight per lane | far below the probe | 82 GB/s (22% of 368) |
| vectorized loads, 4 B/lane | about 2× | **121–136 GB/s (34–37%)** |
| vectorized loads, 8 B/lane | another 10–20% | 127 GB/s (35%), not kept |
| Q4_0, scalar → 2 B/lane | half the bytes, similar time | 43 → 56 GB/s (12 → 16%) |

**The 70% target was not met.** The kernel is instruction- and request-bound, not short of memory bandwidth: doubling the bytes per lane did not help, and the same kernel reaches only 35% of a streaming probe. Multiple rows per simdgroup (the third planned step) was not built. On the whole model the vectorization was still worth 23 to 46% (SmolLM2 269–290 → 330; OLMoE Q8_0 83.8 → 117.5; Q4_0 82.4 → 119.9), which is the number to quote.

### 3.3 The KV cache ablation

One cached step against one full recompute of T + 1 tokens (SmolLM2, Metal, faster of two runs):

| T | Cached | Full recompute | Ratio | Modeled KV reads (cached / recompute) |
| --- | --- | --- | --- | --- |
| 64 | 3.53 ms | 211.16 ms | 59.9× | 2.9 MiB / 94.3 MiB |
| 256 | 6.20 ms | 1155.56 ms | 186.3× | 11.3 MiB / 1.4 GiB |
| 1,024 | 16.49 ms | 9912.33 ms | 601.2× | 45.0 MiB / 22.6 GiB |

The cached column grows about linearly and the recompute column about quadratically. On the CPU the same comparison is 3.9 tokens/s without the cache against 30 to 31 with it, for byte-identical text.

### 3.4 The cache layout experiment

Head-major (`[layer][head][position][feature]`) against token-major, cached step at each context length: 3.52 vs 3.96 ms at T = 64 (11% faster), 6.18 vs 6.48 at 256 (5%), 16.48 vs 17.70 at 1,024 (7%), 30.25 vs 32.97 at 2,048 (9%). Head-major keeps one head's positions contiguous, which is what attention scans, and remains the default.

### 3.5 Startup, memory and the file

- The 52-kernel library compiles at start-up; M5 measured 61 to 69 ms for the first process to see 18 kernels' source and 1 to 2 ms once the system had cached it, and the M13 bench runs loaded and compiled the full library before timing (75 to 95 ms for the real files' metadata and weights mapping).
- Weights are the memory-mapped file, bound to the GPU without a copy: 138 MiB (SmolLM2), 6.9 GiB (OLMoE Q8_0), 3.7 GiB (Q4_0).
- The KV cache is F32: 45 KiB per position per slot for SmolLM2, 256 KiB for OLMoE (1 GiB at 4,096 positions per slot). The budget is `slots ×` that, printed at start-up and equal to the allocation exactly.

### 3.6 Continuous batching

`swiftinfer bench --batch 1,2,4,8,16`, release build, M2 Max, machine not idle, different prompts per sequence, forward pass only (greedy choice and scheduler excluded). Every batch size's parity row passes: each sequence generates the tokens it generates alone through the single-token step. GPU dispatch count is 340 for OLMoE and 484 for SmolLM2 at every batch size (the dense single-token step is 483; the extra dispatch is `gather_rows`).

| Model | Single | B=2 | B=4 | B=8 | B=16 |
| --- | --- | --- | --- | --- | --- |
| SmolLM2 Q8_0, batch tok/s | 359 | 674 (1.87×) | 1,165 (3.24×) | 1,660 (4.62×) | 2,114 (5.88×) |
| SmolLM2 per sequence | 359 | 337 | 291 | 208 | 132 |
| OLMoE Q8_0, batch tok/s | 120 | 207 (1.71×) | 238 (1.97×) | 196 (1.62×) | 197 (1.63×) |
| OLMoE Q4_0/Q6_K, batch tok/s | 120 | 201 (1.67×) | 227 (1.89×) | 157 (1.30×) | 179 (1.48×) |

Prefill of one prompt in chunks, last-token logits bit-identical to the single-token path at every chunk size:

| Model / prompt | One token per pass | Chunk 4 | Chunk 16 | Chunk 32 |
| --- | --- | --- | --- | --- |
| SmolLM2 Q8_0, 128 tokens | 389 ms, 329 tok/s | 108 ms, 1,184 (3.6×) | 48.7 ms, 2,626 (8.0×) | 39.2 ms, 3,269 (9.9×) |
| OLMoE Q8_0, 64 tokens | 574 ms, 112 tok/s | 425 ms, 151 (1.4×) | 316 ms, 202 (1.8×) | 289 ms, 222 (2.0×) |
| OLMoE Q4_0/Q6_K, 64 tokens | 744 ms, 86 tok/s | 344 ms, 186 (2.2×) | 330 ms, 194 (2.3×) | 349 ms, 184 (2.1×) |

The dense model keeps gaining with B while per-sequence rate falls: a batch of 16 is 5.9× the single-token rate, not 16×, because the GEMV tile is 8 vectors and a second tile re-reads the non-expert weights. OLMoE gains less (1.6–2.0×) because its expert GEMVs run per `(item, expert)` pair without token grouping, so the dominating expert slabs are re-read when tokens share an expert; for the same reason batch 8/16 does not improve on batch 4. The CPU batch path runs the slots sequentially (32–33 tok/s at B = 1 and 2).

## 4. Reproduction

```sh
git clone <this repository> swiftinfer && cd swiftinfer
swift build -c release
scripts/fetch-models.sh get smollm2-135m-q8
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32 --backend metal
.build/release/swiftinfer check
scripts/test.sh
scripts/check-shaders.sh            # with Xcode's Metal Toolchain
scripts/test.sh --validate          # the Metal tests under validation and the gate
.build/release/swiftinfer serve models/SmolLM2-135M-Instruct-Q8_0.gguf --port 8080 --backend metal --slots 4
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf --backend metal --batch 1,2,4,8,16 --tokens 64 --prefill-tokens 128
/tmp/sdk/bin/python scripts/sdk-smoke/smoke.py --base-url http://127.0.0.1:8080/v1   # optional, with openai installed
```

**Fresh-clone walkthrough (run on this machine after M12).** The repository was cloned to a new directory; `scripts/fetch-models.sh get smollm2-135m-q8` downloaded and verified 144,811,360 bytes; `swift build -c release` finished in 19.8 s; both backends wrote **byte-identical text** (the diff was empty); `swiftinfer check` passed all **40** kernel checks; `scripts/test.sh` passed **481 tests in 50 suites**, with the large-model tests skipping visibly; `serve` answered `/v1/models` and the optional OpenAI Python SDK smoke test passed. That is M10's exit criterion, with the M11/M12 server included. M13 was verified on this working copy with all three model files present: **560 tests in 58 suites**, **84** kernel checks, **19** twins / **22** validation reports, **52** shaders / **1,575** lines, and a live 2-slot Metal server answering two concurrent chat requests. M14 adds the streaming REPL and brings the suite to **565 tests in 59 suites**; a piped two-turn SmolLM2 Metal run streamed at 341 and 306 tokens/s with first tokens at 0.12 s and 0.05 s.

To reproduce the larger numbers, fetch `olmoe-q8`/`olmoe-q4` and run `bench`; the tests and goldens need no Python, no llama.cpp and no network.

## 5. Limitations, explicitly

1. **Speed is baseline speed.** The GEMV is one weight per lane; the best isolated Q8_0 GEMV is 34 to 37% of the streaming probe, and the M9 70% target was missed. Model shares of the ceiling are 13% (SmolLM2), 40% (OLMoE Q8_0) and 23% (OLMoE Q4_0).
2. **The CPU is an oracle.** 30 tokens/s for a 135 M dense model and about 7 for OLMoE; it exists to be right and readable, not fast.
3. **The Metal context is 4,096 positions**, because the attention scores live in threadgroup memory. A longer context needs the online softmax of P019.
4. **Batching is slot-based and bounded.** KV slots reserve their full `--ctx` capacity (no paged or ring cache), so memory grows linearly with `--slots`; the GEMV tile stops at 8 vectors and re-reads weights for wider batches; MoE expert GEMVs do not group tokens by expert, so MoE batches gain 1.6–2.0× rather than linearly; the CPU batch backend is a sequential oracle; the CLI's single-sequence session still prefills one token per pass; and there is no speculative decoding.
5. **Q4_0 is not faster than Q8_0** on this kernel (119.9 against 117.5 tokens/s), even though it reads half the bytes; the kernel is not bandwidth-bound.
6. **The MoE is not optimized.** It reaches 40% of its ceiling; there is no expert cache, grouped gating or token-grouped prefill. Prefill of a large MoE prompt touches nearly every expert and loses the sparsity benefit.
7. **Format breadth stops at F32/F16/BF16/Q8_0/Q4_0/Q6_K.** Q4_K/Q5_K and the `qwen2`/`qwen3moe` architectures are not built; Q6_K has a GEMV kernel only (an output-head format), and a Q6_K embedding is refused.
8. **Some optional M9 parts are not built:** F16 KV cache, fused RMSNorm+GEMV, a true multi-row GEMM tile, `MTLBinaryArchive`, and the `xctrace` cross-check. Chunked batch prefill (the batched GEMV path) arrived in M13.
9. **The HTTP server is a local development server.** It serves up to `--slots` requests concurrently (default 4 on Metal, 1 on the CPU) with a FIFO queue for the rest; it has no TLS, no keep-alive or pipelining, no rate limits, no `--max-waiting` 503, and an optional bearer key only. The hand-written parser is tested but not hardened. Tool calling, structured outputs, reasoning and non-text input are refused with a 400.
10. **Parity with llama.cpp is rank- and gap-based, not bit equality.** llama.cpp quantizes activations (C11) and differs from itself by up to 1.07 logits across its own configurations; the tolerances are the measured noise floors.
11. **The tokenizer's Unicode table differs from llama.cpp's** (Swift 17.0 against llama.cpp 15.1): 9,039 scalars are classified differently, which changes 93 of 198,858 probed SmolLM2 texts and none for OLMoE. It is recorded with an example and a test.
12. **The chat templates are hard-coded presets** for the two models, checked against jinja2-rendered goldens; there is no Jinja at runtime, so a different model with a different template needs a new preset and a new golden.
13. **llama.cpp is a development-only oracle.** The build and the program never need it; golden files are committed, and tests that need the tool skip visibly without it.
14. **The engine is not hardened.** No untrusted-input server, no sandboxing of model files beyond the GGUF validation, no rate limits, no accounts. The plan's server notes (R15) describe what a hardened server would still need.
15. **The REPL is a line-oriented loop, not a shell.** It loads one GGUF file named on the command line; there is no model registry or download, no readline history or editing beyond the terminal's line discipline, no spinner, and no Ctrl-C cancellation. Replies stream on standard output while prompts (only on a terminal) and statistics go to standard error, and `/set` changes five sampling and length parameters; `--system` is fixed at start-up.

## 6. What would come next

- Build the M9 third step (multiple rows per simdgroup) and profile with `xctrace`; the roofline miss is the clearest open measurement.
- Improve batching: token-grouped expert prefill, a larger GEMM tile, and a paged or ring KV cache so slots stop reserving full capacity.
- The optional M9 items: Q4_K/Q5_K, F16 KV, fused RMSNorm+GEMV.
- The optional stateful Responses stretch (`previous_response_id`, `GET /v1/responses/{id}`) and the SDK shape diff against `llama-server`.

Nothing in the engine needs to change for those; the plan says where each one attaches.

## 7. References

- The course: [Inference School](../vendors/inference-school/README.md), pinned submodule; [P047] is its capstone.
- llama.cpp (MIT): the reference runtime for the tokenizer and golden outputs, read as source and run as a dev-only tool, never linked.
- The GGUF specification and the model files' own headers; the pinned files and hashes are in the plan's Appendix A.
- The plan: [`docs/plans/initiative.md`](plans/initiative.md), with the milestone results, decisions (D1 to D19) and risks (R1 to R19).

[P047]: ../vendors/inference-school/Problems/047-capstone-inference-engine/README.md
