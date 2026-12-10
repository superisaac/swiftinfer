# 04 · The dense model on the CPU

Milestone M4 runs a real model from start to finish: the forward pass of a llama-family decoder, a KV cache, a sampler, and the loop that turns a prompt into text. It is deliberately the slow, readable version. The Metal kernels of M5 are measured against it, so it has to be right before it is fast, and the question of this chapter is how anyone can know that it is. A wrong transposition, a RoPE pairing from the wrong convention or a lost tied head gives text that is fluent and wrong (plan risk R2), and nothing downstream can tell. So the model is checked three ways: against numbers worked out by hand, against an independent full-sequence reference written in Double, and against llama.cpp itself.

**Course lessons:** P013 (embedding lookup), P015 (RoPE), P016 (causal attention), P018 (MHA, MQA and GQA), P022 and P023 (the KV cache: preallocate and append, then attend), P035 (the decoder block), P038 (logits and sampling), P039 and P040 (prefill and the decode step).

## What exists after M4

| Path | What it is |
| --- | --- |
| `Sources/SwiftInfer/Model/ModelConfig.swift` | `ModelConfig`, read from the metadata. A missing key is an error, a key the engine cannot honor is an error, and nothing silently defaults. |
| `Model/ArchSpec.swift` | `ArchSpec.llama`: the one architecture-specific choice so far, the RoPE pairing. |
| `Model/ModelWeights.swift` | `ModelWeights` and `LayerWeights`: every tensor bound by name, its dims and format checked, the head tied when `output.weight` is absent. |
| `Model/ModelError.swift` | The typed errors of the three files above. |
| `CPU/CPUKernels.swift` | `cpuRMSNorm`, `RopeAngles` and `cpuRope`, `cpuSoftmax`, `cpuSwiGLU`, `cpuAdd`: the small functions, each with a known answer worked out by hand. |
| `CPU/CPUGEMV.swift` | The matrix-vector product, read straight from the mapped file and spread over the cores. |
| `CPU/CPUAttention.swift` | One query per head against the cache, with grouped KV heads. |
| `CPU/CPUModel.swift` | `CPUModel.step`: one token through every layer. Its header comment is the whole algorithm. |
| `KV/KVLayout.swift`, `KV/CPUKVCache.swift` | Where a (layer, head, position) lives and what that costs; the cache and its checks. |
| `Sampling/SeededGenerator.swift`, `Sampling/Sampler.swift` | SplitMix64, and P038's policy in its fixed order. |
| `Session/DecoderBackend.swift`, `GenerationSession.swift`, `GenerateReport.swift` | What a backend must do, the prefill-and-decode loop, and the command behind `swiftinfer generate`. |
| `Tests/SwiftInferTests/Support/TinyModel.swift` | Tiny llama models written as GGUF files in any format and head layout, and `ReferenceTransformer`, a Double model that shares no code with the library. |
| `Support/GenerationGoldens.swift`, `Fixtures/generation-goldens.json`, `scripts/gen-generation-goldens.py` | llama.cpp's greedy continuations of four prompts with the five likeliest tokens at every step, and its noise floor. The script regenerates the file; the tests need neither it nor llama.cpp. |
| `Package.swift` | One line added: the library is built with `-O` even in the debug configuration (see "What went wrong"). |

## Try it

```sh
swift build -c release
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 32
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "The capital of France is" --max-tokens 12 --temp 0.8 --top-k 40 --seed 7
scripts/test.sh --filter 'CPUModelTests|GenerationSessionTests|SamplerTests'   # the model without any model file: about a second
scripts/test.sh --filter 'GenerationGoldenTests|RealModelRecomputeTests'       # SmolLM2 against llama.cpp: about 20 seconds
```

The text goes to standard output and the report to standard error, so `generate … > out.txt` keeps only the text. The first command:

```
, I was a young man, a young woman, and a young man again. I was a young man, a young woman, and a young man again
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
backend       cpu: the readable reference implementation, which favors clarity over speed
load          35 ms (the weights stay memory-mapped: pages are read as they are first used)
KV cache      36 positions, 1.6 MiB (45.0 KiB per position)
prompt        4 tokens
prefill       4 tokens in 0.12 s (32.1 tokens/s)
decode        31 steps in 0.98 s (31.6 tokens/s)
finish        length after 32 generated tokens
sampling      greedy
```

The same prompt and the same model always give this text, whatever the number of cores: greedy decoding draws nothing, and the matrix products are summed in a fixed order. The report says what ran. `backend` is the label that P047 asks for: a CPU run is never called a Metal run, and the prefill and decode speeds are measured, not modeled. The second command samples instead, with a fixed seed, so it is repeatable too:

```
 Paris. The capital of France is Paris.

Both
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
backend       cpu: the readable reference implementation, which favors clarity over speed
load          36 ms (the weights stay memory-mapped: pages are read as they are first used)
KV cache      17 positions, 765.0 KiB (45.0 KiB per position)
prompt        5 tokens
prefill       5 tokens in 0.15 s (32.3 tokens/s)
decode        11 steps in 0.41 s (26.5 tokens/s)
finish        length after 12 generated tokens
sampling      temperature 0.8, top-k 40, seed 7
```

## One token through the model

```
token ─► embedding row ─► ┌ for each of the 30 layers ─────────────────────────────────────────┐
                          │  n = RMSNorm(x)             q, k, v = Wq n, Wk n, Wv n            │
                          │  RoPE on q and k            append k and v to the cache           │
                          │  a = attention(q, cache)    x = x + Wo a                          │
                          │  n = RMSNorm(x)             x = x + Wdown (silu(Wgate n) · Wup n) │
                          └────────────────────────────────────────────────────────────────────┘
                          ─► RMSNorm ─► Woutput ─► 49,152 logits
```

That is `CPUModel.step`, about 50 lines with its checks. The prompt goes through the same step, one token at a time (plan D6), which is also how the cache fills. Each convention of the plan that the code depends on has a name (C1 to C13), used in comments and in test names, so a failing test points at the ledger row.

- **Orientation (C1).** Every matrix is `[columns, rows]` with the first dimension contiguous, and `y[r]` is the dot product of row `r` with `x`. `blk.0.attn_k.weight` has dims `[576, 192]`: 192 rows of 576 numbers, a map from the 576-wide stream to 3 KV heads of 64. `ModelWeights` requires exactly these dims, so a transposed matrix is an error even when it is square.
- **RMSNorm (C12).** `x_j / sqrt(mean(x²) + ε) · w_j`. The epsilon is inside the root, and the weight is used directly, not as `1 + w`. P035's worked values are the known answer: `[3, 4]` with weight 1 gives `[0.8485, 1.1314]`. A test with ε = 0.05 makes "inside" and "outside" differ by far more than rounding.
- **RoPE (C6).** Pair `i` of the rotated features turns by `position · base^(-2i/n)`. Which two features form pair `i` is the convention: `llama` pairs `(2i, 2i + 1)`, and the models of M7 will pair `(i, i + n/2)`. A model trained with one gives garbage with the other, so `ArchSpec` carries the choice and both are implemented and tested. SmolLM2 rotates all 64 features of a head, and `rope.dimension_count` can name fewer: the rest pass through unchanged.
- **Attention (C13, P016, P018).** Query head `h` reads KV head `h / (Hq / Hkv)`: SmolLM2's 9 heads share 3 KV heads, three each. The scores are scaled by `1/√dh`, there is no mask to build because only positions up to the current one are in the cache, and the new token's key and value are **appended before** attending, so it attends to itself (P023).
- **SwiGLU.** `silu(gate) · up` with `silu(x) = x / (1 + e^-x)`, so `silu(1) = 0.7311`.
- **The tied head (C9).** SmolLM2 has no `output.weight`: the head is the embedding matrix itself, 49,152 rows of 576, read through the same product. A test shows that a tied model gives, bit for bit, the logits of a model whose separate head is a copy of the embedding.

### Float32 between kernels, Double inside them

Activations and the cache are Float32. Inside a kernel, a dot product, a sum of squares, the attention sums and the softmax accumulate in Double, and `exp`, `pow`, `sin` and `cos` run in Double (plan D16; the plan first said Float32 accumulation). An oracle should be more accurate than what is compared with it, so that the order of a sum does not show up in the comparison. Speed was not the point and did not suffer: see the report above.

### The weights stay in the file

`cpuGEMV(weight, in: file, x:)` reads each row of a matrix from the memory-mapped file in its stored format and decodes it while it is summed (`GGMLType.dot`, M2). Nothing is converted ahead of time, so a Q8_0 matrix costs about a byte per weight in memory, as on disk. Rows are independent, so they are cut into one contiguous block per worker and run through `DispatchQueue.concurrentPerform`. Each row is computed by one thread in a fixed order, which makes the answer the same for 1 worker and for 200: a test compares them bit for bit. This is the only place the CPU model uses threads, and the only unsafe pointer that threads share (each writes its own rows of one output buffer); the header of `CPUGEMV.swift` says why that is sound.

## The KV cache

The layout is `[layer][kvHead][position][headDim]`, in Float32, for `capacity` positions per layer, allocated once. `KVLayout.offset(layer:head:position:)` is the only code that knows the order of the three indices, so the layout can change in one place (M6 compares it with token-major by measurement, which P024 asks for). Head-major makes each head's keys for consecutive positions one contiguous run, which is what the attention loop reads. The budget is `2 · L · T · Hkv · dh · 4` bytes, and a test makes the formula equal the bytes that were allocated:

| | Per position | At 4,096 positions |
| --- | --- | --- |
| SmolLM2: 30 layers, 3 KV heads, head dimension 64 | 46,080 bytes (45 KiB) | 180 MiB |
| OLMoE: 16 layers, 16 KV heads, head dimension 128 | 262,144 bytes (256 KiB) | 1 GiB |

`CPUKVCache.append` checks everything before it writes anything: the layer exists, the position is the next free one, the position fits, and the key and the value each have exactly `Hkv · dh` elements (both too short and too long). Truncation can only cut back, in every layer at once. `CPUModel.step` uses that to repair a step that fails half way: layers that had already run are one position ahead, and truncating to the length the step started with makes them agree again, so a failed step leaves no trace.

## Sampling

P038 fixes the order, and the code follows it: rank the tokens by logit descending, ties by smaller ID; keep the first `k`; softmax of the kept logits at the temperature; keep the shortest prefix whose probability reaches `p` (the token that crosses `p` stays); renormalize; draw once. Greedy decoding skips all of it and draws nothing.

Two numbers from the lesson are the known answers. Logits `[2, 1, 0]` at temperature 1 have probabilities `[0.6652, 0.2447, 0.0900]`; with `k = 2` they become `[0.7311, 0.2689]`. The draw is a number in [0, 1) from SplitMix64, the top 53 bits of each output divided by 2⁵³, and the answer is the first candidate whose cumulative probability exceeds it. The generator is checked against the first outputs of an independent implementation (seed 0 starts `0xE220A8397B1DCDAF`; its first draw is 0.8833). A stochastic call draws **exactly once**, even when one candidate is left, so a seed gives the same stream of draws however the filters are set; a test checks that inserting one call changes everything after it and nothing before it.

## The session loop

```
prefill   for each prompt token: logits = step(token, next position)      only the last logits are used
decode    token = sample(logits)
          EOS                     stop: finish eos. The token is neither delivered nor counted.
          callback says false     stop: cancelled
          generated == limit      stop: length. The last token is never fed back.
          cache is full           stop: contextFull
          logits = step(token, next position)
```

`GenerationSession` is written once for every backend and every caller; M5's Metal model, `chat` and the server will use it unchanged. The contract is a request (prompt IDs, a token limit, sampling parameters), a callback that sees each token with the text it completes and can say stop, and a result with the finish reason, the tokens, the text and the timings. The text comes from M3's streaming decoder, so a character split over several tokens is held back until it is complete, and what is still held when generation stops is written last (an unfinished character becomes U+FFFD). The text of a result equals the decoded IDs.

Only the model's own EOS ID ends a generation. llama.cpp stops on a longer list of end-of-generation tokens, which M6's chat loop may need to match. Prefix reuse is M6: every call here starts from an empty cache.

## How the tests prove it

M4 adds 150 tests in 11 suites, so the test target grows from 207 tests in 24 suites to 357 in 35. The tests that need no model file run in about a second. The two suites that run SmolLM2 take about 20 seconds (a debug build whose library is optimized, plan D17), and a full run takes 25 to 32 seconds of test time under either toolchain. A test that needs the model file, or llama.cpp, is skipped with a visible message when it is absent; the comparison with llama.cpp reads a committed file and needs neither llama.cpp nor Python.

- **Numbers worked out by hand.** RMSNorm of `[3, 4]`; RoPE's worked example for both pairings; SwiGLU at 0, 1 and −1; softmax at ±10,000; attention over a two-position cache; the sampler's `[0.6652, 0.2447, 0.0900]`; SplitMix64's first outputs; the KV budget. Each was derived from the rule before the code ran.
- **An independent reference.** `ReferenceTransformer` runs the whole sequence at once in Double with a causal mask and no cache, and writes RoPE as one formula per feature. The model runs one token at a time through the cache. They share no code, and they must agree on the logits of every position within 1e-4, which is the exit criterion "cached equals full recompute". The test builds 14 models: F32, F16, Q8_0 and Q4_0 weights; GQA, plain multi-head and multi-query attention; a tied head with two formats; partial rotary; one and three blocks; a head of 16 that makes the query matrix not square; an epsilon of 0.05 with a base of 100; another seed. The worst difference in any of them is 1.6e-6.
- **Teeth.** A comparison that cannot fail proves nothing, so a test runs the reference with the wrong RoPE pairing, the wrong epsilon, the wrong base and the wrong number of rotated features, and requires each to disagree by far more than 1e-4 (0.8 to 4.0 on the tiny model).
- **The real model against the same reference.** `FileWeights` lets the reference read SmolLM2's tensors from the file, and 10 positions (the 4-token prompt and 6 golden tokens) give 10 × 49,152 logits. **The worst difference is 1.05e-5.** The comparison notices the usual mistakes: the other RoPE pairing is off by 9.6, a base of 10,000 by 1.3, an epsilon of 1e-6 instead of 1e-5 by 0.004. The reference borrows the library's row decoder and matrix product, which have tests of their own (M2 and above); what it checks is the wiring of the model. A fresh recompute (a new cache, the same tokens) is bit-identical to the cached run at positions 0, 3, 6 and 9, and a rollback on the real model reproduces its logits exactly.
- **llama.cpp, and its noise floor.** Four prompts (three of 32 greedy tokens, one chat turn that ends in EOS after 7) were run through llama.cpp once, and `generation-goldens.json` keeps the prompt IDs, the greedy continuation with the five likeliest tokens at every one of the 104 steps, and the ten largest raw logits at the last prompt position. It also keeps something unusual: how far llama.cpp's own other configurations are from the reference run. Its F16 KV cache and its Metal backend move the logits at the last prompt position by up to **1.07** (means 0.14 to 0.37), and its CPU path rounds the activations to Q8_0 (C11), which this engine does not do. A tolerance tighter than that noise would test llama.cpp's rounding, not this model. So the comparison is by rank and by gap, and every tolerance is set against the measured floor rather than tuned to the output:
  - **Teacher forcing**: this engine is fed llama.cpp's own tokens, and at each of the 104 steps its top choice must be llama.cpp's, unless the two are a near tie for both engines (a gap under 0.5 in log-probability, and at most two such steps). One step disagrees, the last of the chat turn: llama.cpp puts EOS ahead by 0.081, this engine puts token 657 ahead by 0.057.
  - **Gaps**: the distance from the leader to each of the other four candidates agrees with llama.cpp's within 1.0 at every step (measured worst 0.31, 0.34, 0.58, 0.33 for the four prompts) and within 0.35 on average (measured 0.10, 0.10, 0.15, 0.13). Gaps rather than values, because the server's log-probabilities and the debug tool's logits differ by a normalizer.
  - **Raw logits**: the ten largest at the last prompt position are within 1.25 times the largest difference llama.cpp shows against itself on that prompt (measured worst 0.95, 0.27, 0.29 against floors of 1.07, 0.92, 0.76).
  - **Free running**: the exit criterion itself. For all three 32-token prompts this engine's greedy continuation **equals llama.cpp's token for token** (zero disagreements in 96 steps), and the chat turn equals it for 7 tokens and then sits on the near tie above. A broken model fails these tests by a wide margin: a transposed matrix, the wrong pairing, a wrong GQA mapping or a lost tied head give gaps off by whole units and a different top token almost everywhere.
- **The session, with a scripted backend and with real tiny models.** A backend that follows a table of successors lets every stop reason be driven exactly (EOS, the limit, a full cache, cancellation, a prompt that fills the context), and a real tiny model with the toy tokenizer must produce, greedily, the tokens that the full-sequence reference picks, for four seeds.
- **Refusals.** 19 tests for the configuration (every required key missing, wrong types, every unsupported key, rope scaling) and 19 for the weights (every tensor missing, seven transposed matrices, a norm in the wrong format, a stray tensor), each asserting the typed error and what it names.
- **A step that fails half way.** Wherever a step stops, in layer 1 before it has stored anything, in layer 2 after two layers have, or at the head after all of them, every layer is cut back to the length the step started with, and the same step on the unbroken model stores a position in each layer. The broken model comes from an `internal` initializer of `ModelWeights`; see the planted bugs below for why.

### Bugs planted on purpose

A test that has never failed has not been shown to work, and these passed the first time they ran. So 131 bugs were planted, one at a time, in the library itself, which was restored byte for byte after each run (a digest comparison): in the kernels, the attention loop, the matrix product, the cache and its layout, the model step, the weight and configuration checks, the sampler and its generator, the session loop and the command. The M4 test set was run against each. **130 of the 131 are caught**: 125 by a named test failure, and 5 only because the test process crashed (an out-of-range access traps, which ends the whole run and names no test). The 131st is an equivalent bug, explained below. None of them needs a model file or llama.cpp: the eight suites that need neither catch all 130, and SmolLM2's two suites are the second line. The counts of failing tests run from 1 to 34, with a median of 2, and 54 bugs are caught by exactly one test.

| Planted bug | Tests that fail |
| --- | --- |
| RMSNorm: the epsilon is added outside the square root | 3 |
| RMSNorm: the weight is applied as 1 + w | 7 |
| RMSNorm: a sum of squares, not a mean | 7 |
| RMSNorm: the epsilon is fixed at 1e-5, whatever the file says | 3 |
| RoPE: the frequency exponent is -i/n, not -2i/n | 6 |
| RoPE: the angle uses position + 1 | 4 |
| RoPE: one of the two rotated features has its sign flipped | 7 |
| RoPE: llama's adjacent pairs use the half-offset pairing | 6 |
| RoPE: the half-offset style uses adjacent pairs | 2 |
| RoPE: only the first head rotates | 5 |
| RoPE: the last pair is not rotated | 4 |
| RoPE: pair i turns with the frequency of pair i + 1 | 6 |
| RoPE: the base is fixed at 10,000, whatever the file says | 4 |
| Softmax: the maximum is not subtracted | 2 |
| Softmax: divided by the count, not by the sum | 8 |
| SwiGLU: silu is taken of the up projection, not of the gate | 5 |
| SwiGLU: the up projection is not multiplied in | 5 |
| SwiGLU: the sigmoid has the wrong sign | 5 |
| SwiGLU: the gate is a ReLU | 5 |
| Residual add: the sum replaces the stream instead of joining it | 5 |
| Attention: the scores are not scaled | 5 |
| Attention: the scores are divided by dh, not by the root of dh | 4 |
| Attention: query head h reads KV head h mod Hkv, not h / group | 5 |
| Attention: every head scores against the keys of KV head 0 | 4 |
| Attention: position 0 is not scored | 5 |
| Attention: the weighted sum reads the keys, not the values | 10 |
| Attention: the values are read one position late | 5 |
| Attention: the newest value is left out of the sum | 5 |
| GEMV: the last row of the last worker's block is not computed | 2 |
| GEMV: the block size rounds down, so the last rows have no worker | 6 |
| GEMV: every row is read one row late | 5 |
| GEMV: a vector longer than a row is accepted | none (equivalent, see below) |
| KV layout: token-major offsets | 1 |
| KV layout: the offset ignores the layer | 7 |
| KV layout: a zero dimension is accepted | 1 |
| KV layout: an element count that overflows is accepted | 1 |
| KV layout: a byte count that overflows is accepted | 1 |
| KV budget: one store is counted, not two | 4 |
| KV budget: the bytes per position ignore the layer count | 1 |
| KV cache: the position equal to the capacity is accepted | crash |
| KV cache: a position beyond the next free one is accepted | 2 |
| KV cache: the value slot receives the key | 12 |
| KV cache: truncation cuts layer 0 only | 4 |
| KV cache: the length is the largest layer count, not the smallest | 2 |
| KV cache: truncation may extend the cache | 1 |
| KV cache: a layer past the last is not refused | crash |
| KV cache: a key longer than one position is accepted | 1 |
| KV cache: a value shorter than one position is accepted | crash |
| KV cache: truncation to a negative length is accepted | 1 |
| KV cache: the value store is one element short | crash |
| Model: the key is not rotated | 5 |
| Model: the query is not rotated | 4 |
| Model: RoPE gets position + 1 (no logit changes; the cache does) | 1 |
| Model: rope.dimension_count is ignored, every feature rotates | 3 |
| Model: the feed-forward block normalizes with the attention weight | 4 |
| Model: no final norm before the head | 4 |
| Model: attention reads the stream without its norm | 5 |
| Model: the attention output replaces the stream | 4 |
| Model: the feed-forward output replaces the stream | 4 |
| Model: gate and up are swapped | 4 |
| Model: the head always uses the embedding | 5 |
| Model: key and value are stored in each other's slot | 5 |
| Model: the token does not attend to itself | 4 |
| Model: a negative token is not refused | crash |
| Model: a step that fails half way leaves the layers out of step | 1 |
| Model: the embedding row of token - 1 | 5 |
| Model: the feed-forward norm reads the attention input, not the stream | 4 |
| Weights: a transposed matrix is accepted | 1 |
| Weights: a tensor that nothing uses is accepted | 3 |
| Weights: the tied-head test is inverted | 34 |
| Weights: a norm in a format other than F32 is accepted | 1 |
| Weights: a norm with NaN or infinity is accepted | 1 |
| Weights: llama.vocab_size is not compared with the embedding | 1 |
| Weights: the width of the embedding is not checked | 1 |
| Weights: a matrix with no CPU decoder is accepted | 1 |
| Weights: an embedding with no CPU decoder is accepted | 1 |
| Config: an absent head_count_kv means 1, not Hq | 1 |
| Config: attention.key_length is ignored | 5 |
| Config: rope.dimension_count is ignored | 3 |
| Config: a missing rope.freq_base becomes 10,000 | 1 |
| Config: a missing epsilon becomes 1e-5 | 1 |
| Config: logit_scale is not refused | 1 |
| Config: final_logit_softcapping is not refused | 1 |
| Config: a rope.scaling.type other than none is accepted | 1 |
| Config: a rope.scaling.factor other than 1 is accepted | 1 |
| Config: a value_length that differs from the key length is accepted | 1 |
| Config: Hq that is not a multiple of Hkv is accepted | 1 |
| Config: an odd head dimension is accepted | 1 |
| Config: rope.dimension_count above the head dimension is accepted | 1 |
| Config: an epsilon of 1 or more is accepted | 1 |
| Sampler: greedy takes the last of equal logits | 1 |
| Sampler: equal logits are ranked by the larger ID first | 2 |
| Sampler: top-p drops the token that crosses p | 2 |
| Sampler: top-p needs the sum to exceed p, not to reach it | 1 |
| Sampler: no draw is taken when one candidate is left | 1 |
| Sampler: the temperature multiplies the logits | 2 |
| Sampler: top-k keeps k + 1 tokens | 3 |
| Sampler: the kept probabilities are not renormalized | 1 |
| Sampler: NaN and infinite logits are accepted | 1 |
| Sampler: every interval boundary of the draw sits a thousandth too low | 1 |
| Sampler: top-p 0 is accepted | 1 |
| Sampler: top-p above 1 is accepted | 1 |
| Sampler: top-k 0 is accepted | 1 |
| Sampler: a negative temperature is accepted | 1 |
| Sampler: an infinite temperature is accepted | 1 |
| Sampler: greedy decoding takes a draw | 1 |
| SplitMix64: the increment constant is wrong in its last digit | 3 |
| SplitMix64: a multiplier constant is wrong in its last digit | 3 |
| SplitMix64: a draw keeps 52 bits, not 53 | 4 |
| Session: the EOS token is counted as generated | 5 |
| Session: BOS ends the generation instead of EOS | 7 |
| Session: the last token is fed back into the model | 2 |
| Session: a full context is noticed one token late | 2 |
| Session: the callback's false is ignored | 1 |
| Session: the text the decoder still holds is dropped | 2 |
| Session: a prompt that exactly fills the context is refused | 2 |
| Session: the cache is not emptied before a generation | 1 |
| Session: decode steps are not counted | 4 |
| Session: a tokenizer and a model with different vocabularies are accepted | 1 |
| Session: an empty prompt is accepted | 1 |
| Session: the request's sampling parameters are ignored | 3 |
| Session: a limit of 0 tokens still generates one | 1 |
| Session: renderSpecial is inverted | 1 |
| Session: the logits of the prompt's first token are used, not of its last | 2 |
| generate: the cache is one position too small | 1 |
| generate: --no-parse-special is inverted | 1 |
| generate: the text the decoder still holds is not written | 1 |
| generate: the report calls a CPU run a Metal run | 1 |
| generate: --ctx is ignored | 1 |
| generate: the report leaves out top-k | 1 |
| generate: the report leaves out top-p | 1 |

Five things came out of this.

- **The first run left five bugs alive, so five tests were weaker than they looked.** It had 103 bugs. The cache refused a key that was too short and a value that was too long, but nothing tested the other two directions, in which a key would lose its tail without a word and a value would be read past its end. A RoPE angle that used `position + 1` changed no logit at all (see "What went wrong"), so only a look into the cache shows it. The sampler's cumulative boundaries sat a thousandth too low, and no seeded draw landed in that sliver. And `generate` did not write what the streaming decoder still held back, because no test ended a text in the middle of a character. Each got a test, and the rerun caught all five: four by a named failure, and the value that is too short only by a crash.
- **A second batch, written after the first run showed what kind of gap exists, found six more.** The first batch mostly changed lines that a test plainly exercises. The second took the branches that no first-batch bug touched: the bounds of a parameter, the second check behind a first one, the repair path. It had 26 bugs and left six alive.
  - Three were checks that another check covered by accident. A layout with a zero dimension, or with a size that overflows, is refused by the check meant for it, and also by a later one (`bytes > 0`) with another message, and the test asked only for "some `KVCacheError`". The tests now compare the whole error, and the overflow cases use sizes whose wrapped-around product looks like a believable number (2³² · (2³² + 1) wraps to 2³²), so that only the overflow flag can refuse them.
  - A temperature bound that let −0.5 through, because the test tried only −1.
  - The repair of a step that fails half way. Nothing tested it, because a file that passes the checks of `ModelWeights` cannot make a step fail. The test assembles a model with a matrix of the wrong width in one layer, stopping the step after one layer, after two, and after all of them, through an `internal` initializer of `ModelWeights` that takes the parts as they are. That is library code written for a test, which is why it is not `public` and says so in its comment.
  - One was an **equivalent bug**: `cpuGEMV` checks the length of the vector, and so does `GGMLType.dot` below it, with the same error. Removing the first check changes nothing a caller can see, only where the error is raised, so no test can fail. It stays as a cheap early exit, before any thread starts.
- **A check the tests could not see failing, found by reading this chapter.** The report of the sampled run above listed the temperature and the seed but not `--top-k 40`. The test of the report passed top-k and top-p to `runGenerate` and asserted only that the temperature and the seed were in the text. It now asserts the whole line, and two more planted bugs (leaving out either setting) are caught by it. This is why the table has 131 rows and not 129.
- **The counts say what a bug touches, and a crash is a poor catch.** Inverting the tied-head test fails 34 tests, because every model the suites load goes through that line. A sampler bound fails 1. Five bugs are caught only because the process dies, and which of two tests reports a bug can change from one run to the next, because the tests run in parallel: the bug that makes the value store one element short was caught by a named test in one run and by a crash in another. A crash is a catch, but a reader sees "the test process crashed" and not "this test failed".
- **Fifty-four bugs are caught by exactly one test.** Those are the places where a single test is the whole defence: most of the checks of the configuration and of the weights, the parameter checks of the sampler, and the layout checks above. A second test in front of any of them would be cheap, and none was added.

## What went wrong on the way

- **llama.cpp does not agree with itself.** The plan asked for "logits within a calibrated tolerance", and the first job was to calibrate. Running llama.cpp in its three configurations (CPU with an F32 cache, CPU with its default F16 cache, Metal) and comparing them gave the noise floor above, which no choice of tolerance could have guessed. The fixture stores it next to the golden values, so the tolerances can be re-derived and a new llama.cpp release can be re-measured.
- **Two numbers that look alike are not the same number.** The log-probabilities of `llama-server` and the logits of `llama-debug` differ by a per-position normalizer, so comparing a value from one with a value from the other fails by exactly that constant. Gaps between candidates cancel it.
- **A debug build 70 times too slow.** Unoptimized, one SmolLM2 step took 2.6 seconds, and the 156 steps of the real-model tests took 402 seconds. `@_optimize(speed)` on the two hot functions changed nothing at `-Onone` (7.35 s against 7.05 s for three steps); building the library with `-O` in the debug configuration took a step to 0.03 seconds, as in a release build. `Package.swift` has that one line (plan D17), allowed because the package's only product is the executable. Delete it to step through a kernel in a debugger.
- **A bug that no logit can show.** See the planted bugs: rotating every query and key one position too far leaves every score, and so every logit, unchanged, because attention depends only on the distance between positions. The first run of the planted bugs found it alive. The cache holds the keys after RoPE, and M6's prefix reuse will mix cache entries from different runs, so the position matters; a test now checks the cache itself.
- **The oracle crashed, and it was not our code.** Twice in one full test run, `llama-tokenize` died with SIGBUS (exit status 10). It initializes ggml's Metal backend even to tokenize, the shader compile goes through Apple's shared on-disk compiler cache, and two launches 6 ms apart made one reader fault (`MTLCompilerFSCache`, "FS pagein error"). The cache belongs to every Metal application on the machine, so it was not cleared to reproduce the crash. The test support now starts the first launch alone and retries a death by signal up to three times, and nothing else: an error exit is still an error. Four stress runs of the oracle suites passed afterwards, and no new crash report appeared.

## Deliberate differences from llama.cpp

| llama.cpp | Here | Why |
| --- | --- | --- |
| The CPU backend rounds activations to Q8_0 before a Q8_0 dot product. | F32 activations. | Readable, and a Metal kernel can match it. Parity is by rank and tolerance (C11). |
| Sums in Float32, in an order of its own. | Sums in Double (D16). | See above. |
| Generation ends on a list of end-of-generation tokens. | Only the model's EOS ID. | One rule that is easy to state. M6's chat loop may need the list. |
| Keys such as `logit_scale`, `attn_logit_softcapping` or rope scaling are implemented for the architectures that use them. | Refused with an error that names the key. | Ignoring one would give a model that runs and is wrong. |

## Not covered yet

- Metal. `--backend metal` is refused with a message that names M5; the CPU model is the oracle that M5 is held to.
- Prefix reuse, `--no-kv-cache`, the head-major against token-major experiment and chat templates: M6.
- MoE and the OLMoE architecture (QK-norm, a router, neox RoPE in a real file): M7. `rope.dimension_count` falling back to the head dimension is an assumption that M7 verifies.
- Speed. About 30 tokens per second, which the plan expected to be single digits. Nothing here has been tuned.

## Read the code in this order

1. `CPUModel.swift`: the header comment is the algorithm, and `step` is about 50 lines.
2. `CPUKernels.swift`, then `CPUAttention.swift`: the small functions, then the one loop with a convention in it (GQA).
3. `KVLayout.swift` and `CPUKVCache.swift`: one function for the offset, and the checks before the write.
4. `CPUGEMV.swift`: the file's rows, decoded while summed, and why the threads cannot disagree.
5. `Sampler.swift` and `SeededGenerator.swift`: P038 in order, then SplitMix64.
6. `GenerationSession.swift`, then `GenerateReport.swift`: the loop, then the command around it.
7. `Tests/SwiftInferTests/CPUModelTests.swift` and `Support/TinyModel.swift`: what "equals a full recompute" means, and the reference. Then the header of `GenerationGoldenTests.swift`: how a comparison with llama.cpp is set up when llama.cpp is not exact.
