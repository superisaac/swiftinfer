# 06 · The KV cache, measured, and a chat loop

Milestone M6 does three things to the engine of M4 and M5 that sound unrelated and are not. It **reuses** the cache across requests, so a chat's second turn does not pay for the first one again. It **measures** what the cache is worth, by running one step with it and one without it at three context lengths. And it puts a **conversation** in front of the model, which is what makes reuse visible: every turn re-renders the whole conversation, and the prefix does not change. The chat prompt itself is not improvised: it is the model's own template, checked against a real Jinja engine.

**Course lessons:** P022 (preallocate and append), P023 (cached single-token attention), P024 (the layout shootout), P025 (shared KV heads, exercised by SmolLM2's GQA), P038 and P040 (sampling and decode), P044 (prefill and decode reported apart). Chat templates are not in the course; plan section 7.3 and decision D-4 are the reference.

## What exists after M6

| Path | What it is |
| --- | --- |
| `KV/KVLayout.swift` | The two cache orders (`headMajor`, `tokenMajor`), the three strides a kernel needs, and the budget `2 · L · T · Hkv · dh · b`. |
| `Shaders/Attention.metal` | `kv_append` and `attention_decode` take the strides as arguments, so one kernel serves both orders (P024). |
| `Session/GenerationSession.swift` | `prefill`, prefix reuse by token IDs, `cachedTokenIDs`, `resetCache`, and `usesCache` for the ablation. |
| `Tokenizer/ChatPreset.swift` | `ChatMessage`, `ChatRole`, `ChatSegment`, and the two hard-coded presets. Control tokens are inserted by ID, never spelled. |
| `Session/ChatSession.swift` | `ChatConversation`: one turn is a user message, a rendered prompt, a generation, and the reply appended as text. |
| `Session/ChatReport.swift` | `swiftinfer chat`: the REPL on standard input and output, the header and per-turn report on standard error. |
| `Session/AblationReport.swift` | `swiftinfer bench --ablation`: one cached step against one full recompute at T = 64, 256 and 1,024. |
| `Session/GenerateReport.swift`, `Session/BenchReport.swift` | New rows: `cache` (on, reuse counts, or off), `cache reads` (modeled), the layout in the KV row, `--kv-layout`. |
| `scripts/gen-chat-goldens.py`, `Tests/.../Fixtures/chat-goldens.json` | The dev-only Jinja run and the committed prompts and IDs. |
| `Tests/.../ChatPresetTests.swift`, `ChatSessionTests.swift`, `KVAblationTests.swift` | The M6 suites; new cache-order tests in `KVCacheTests` and `MetalKernelTests`, and a warm-prefill test in `GenerationSessionTests` and `MetalModelTests`. |

## Try it

```sh
swift build -c release

# A conversation: replies to stdout, a report to stderr. /exit quits, /reset forgets everything.
printf 'What is the capital of France?\nAnd of Germany?\n/exit\n' \
  | .build/release/swiftinfer chat models/SmolLM2-135M-Instruct-Q8_0.gguf --max-tokens 24 --ctx 512

# The same prompt on the throughput benchmark, and the cost of the cache, step by step.
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf --ablation
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf --ablation --kv-layout tokenMajor

# The ablation as a flag on one generation: same text, different cost, and a modeled total of the cache reads.
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "Once upon a time" --max-tokens 8 --no-kv-cache
```

The two-turn transcript on this machine (CPU backend, release build, `--max-tokens 24 --ctx 512`):

```text
The capital of France is Paris. It is a city known for its historical landmarks, cultural institutions, and cultural attractions.
The capital of Germany is Berlin. It is a city with a rich history, cultural significance, and a vibrant atmosphere.
```

```text
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
chat          preset smollm2; a blank line is ignored, /exit quits, /reset forgets the conversation
backend       cpu: the readable reference implementation
KV cache      512 positions, 22.5 MiB (45.0 KiB per position)
turn 1        37 prompt tokens (0 reused, 37 prefilled); prefill 1.22 s; decode 23 steps in 0.74 s (31.1 tokens/s); finish length
turn 2        76 prompt tokens (60 reused, 16 prefilled); prefill 0.52 s; decode 23 steps in 0.76 s (30.3 tokens/s); finish length
chat          2 turns
```

The second turn's prompt is 76 tokens; 60 of them were already in the cache. The 16 that ran are the new user turn and the markers that open the assistant's turn, so the prefill fell from 1.22 s to 0.52 s while decode stayed at the same rate. That is the whole point of the cache, and the report says it in one line instead of asking the reader to trust it.

## The prompt is the model's own template

`ChatPreset` has two cases, and neither is a guess. The templates live in each GGUF file's `tokenizer.chat_template`; the presets transcribe them, and M6 rendered **three conversations per model** with jinja2 3.1.6 (`trim_blocks=True, lstrip_blocks=True`) and committed the strings and the `llama-tokenize` IDs. A transcription error is now a test failure rather than a plausible-looking prompt.

```text
SmolLM2  <|im_start|>system\n<system or the default><|im_end|>\n
         <|im_start|>user\n{text}<|im_end|>\n ... <|im_start|>assistant\n
OLMoE    <|endoftext|><|system|>\n{text}\n<|user|>\n{text}\n
         <|assistant|>\n{reply}<|endoftext|>\n ... <|assistant|>\n
```

Three details matter and two of them were found by the oracle:

- **SmolLM2 inserts a default system message** when the first message is not a system message. The preset does too, with the exact text from the template. OLMoE has no default.
- **Control tokens are inserted by ID, not spelled into the text.** `parseSpecial: false` does not switch off *user-defined* tokens in llama.cpp, so writing `<|im_end|>` as text would be ambiguous. SmolLM2's `<|im_start|>` and `<|im_end|>` are control tokens (type 3), so they go in by ID.
- **OLMoE's `<|system|>`, `<|user|>` and `<|assistant|>` are not tokens at all.** Its vocabulary's only control token is `<|endoftext|>`. Those markers are ordinary text and are tokenized by the normal rules. The first version of the preset inserted them by ID and the tokenizer refused them; the `llama-tokenize` IDs in the golden file are what caught it. The plan's table implied "special tokens by name" for both models; the real files refined it.

The chat adds the reply to the message list as **text**, because that is what a client would send back. Re-tokenizing that text may not reproduce the exact token IDs that were generated (a different merge path can end at the same bytes). That only makes the common prefix shorter, never wrong; the report shows the real count.

## Prefix reuse is by token ID

The session keeps `cachedTokenIDs`, the IDs whose keys and values the backend holds. Before a prefill it takes the longest common prefix `n` of those IDs and the new prompt, but never the whole prompt: it reuses `min(n, prompt.count - 1)`, so the last prompt token always runs and its logits exist. Then it cuts both the backend and its own record back to that length and runs only what follows. The rules are IDs, not text, and a test compares a warm prefill's logits with a cold run's: they are bit-identical on the CPU and on the Metal tiny models.

The failure modes are handled rather than hidden: if the session's record and the backend's length ever disagree, both are cut back to the shorter one instead of stepping at the wrong position; a failed step leaves both unchanged; `/reset` empties both. The chat's second turn selects the same token as a cold run of the same rendered conversation, which is plan 7.9's test and M6's exit criterion.

## The ablation: one step against one recompute

A full generation without the cache at T = 1,024 would run `1 + 2 + … + 1,024` model steps, about 2.8 hours at the measured recompute cost. So the ablation measures the law instead of the whole run: at each size, one step that appends to T cached positions, and one step that runs the same T + 1 tokens from an empty cache. Both are run twice and the faster is reported, because the first pays for page faults and shader compilation.

```
T               cached step      full recompute    ratio    KV read (cached / recompute)
64              3.53 ms          211.16 ms         59.9×    2.9 MiB / 94.3 MiB
256             6.20 ms          1155.56 ms        186.3×   11.3 MiB / 1.4 GiB
1024            16.49 ms         9912.33 ms        601.2×   45.0 MiB / 22.6 GiB
```

SmolLM2 Q8_0, release build on an M2 Max, Metal backend, `bench --ablation`; the machine was not idle, and the report says so. The cached step reads T cached positions and grows about linearly; the recompute reads `1 + 2 + … + (T + 1)` and grows about quadratically. The ratio is the evidence, and it needs no tolerance.

On the CPU the same comparison is a slower and simpler sentence: **3.9 tokens per second with the cache off against 30 to 31 with it on**, for byte-identical text. `generate --no-kv-cache` prints the ablation row and the modeled cache reads of every rerun: 8 generated tokens from a 4-token prompt read 12.1 MiB over 60 steps, where the cached run reads only the visible positions of its 11 steps.

## The layout experiment (P024)

Head-major (`[layer][head][position][feature]`) keeps one head's positions next to each other, so the attention kernel's scan over positions is unit-stride. Token-major (`[layer][position][head][feature]`) makes the append of one token contiguous, but an append is one write per token while attention reads the whole cache. The plan asked for the measurement rather than the argument.

The layout is now a parameter with three strides (`layerStride`, `headStride`, `positionStride`), passed to `kv_append` and `attention_decode`, so both orders use the same kernels and the same allocation. Comparing the cached step at each size:

| T | head-major | token-major | head-major is faster by |
| --- | --- | --- | --- |
| 64 | 3.52 ms | 3.96 ms | 11% |
| 256 | 6.18 ms | 6.48 ms | 5% |
| 1,024 | 16.48 ms | 17.70 ms | 7% |
| 2,048 | 30.25 ms | 32.97 ms | 9% |

Head-major wins everywhere measured, which is the reason it stays the default; `--kv-layout tokenMajor` and the `layoutStyle` initializer keep the other order available. At the short contexts of the throughput `bench` (a 4-token prompt, 132 positions) the difference is inside the run-to-run noise, which is why the layout comparison uses the ablation's longer contexts.

## How the tests prove it

M6 adds 22 tests, in three new suites and four existing ones. They need no model file except the chat tests, which need SmolLM2's vocabulary and skip with a visible message without it.

- **`ChatPresetTests`** (6): the six golden prompts, byte for byte, and their `llama-tokenize` IDs; the default system message and its absence; the assistant-turn end token; the exact opening and closing markers; the architecture mapping; an empty conversation and a missing control token as typed errors.
- **`ChatSessionTests`** (2, SmolLM2): a two-turn conversation reuses the first turn's prompt and reply, prefills only the new tokens, appends the reply as an assistant message, gives the same token as a cold run, and `/reset` empties conversation and cache; the REPL's transcript and report.
- **`KVAblationTests`** (5): one row per size and the triangular modeled bytes; bad sizes refused; `bench` in both cache orders with a passing parity row; a token-major model gives the head-major text; `--no-kv-cache` gives the same text with the ablation rows.
- **`KVCacheTests`** (+2): token-major is a bijection onto the same allocation, and both orders hold the same keys and values at different addresses.
- **`MetalKernelTests`** (+1): `kv_append` and `attention_decode` pass parity in both orders, and a hand-computed case gives the same answer in both.
- **`GenerationSessionTests`** (+4): prefix reuse runs only the suffix, never the whole prompt; a shorter prompt cuts the cache back; a repeated request prefills one token; the no-cache run reruns the prefix and selects the same tokens; a real tiny model's warm prefill is bit-identical to a cold one.
- **`MetalModelTests`** (+1): the same warm-prefill test on the GPU.

What the tests deliberately do **not** assert is that one run is faster than another: that measures the machine. The ablation's trustworthiness comes from its structure (two runs, the faster, measured around the backend), and the trend is reported, not enforced.

## What went wrong on the way

- **The OLMoE vocabulary decided the preset.** The plan's table said "special tokens by name", and the first preset inserted `<|user|>` as a token. The GGUF's token types (only `<|endoftext|>` is control) and the golden IDs from `llama-tokenize` said otherwise. The preset now writes those markers as text.
- **The validation twins needed the new strides.** After `kv_append` took the layout as arguments, its twin passed only the old argument list; the two missing ones read whatever was in their place, and the out-of-bounds launch stored nothing. The twin test's message — "nothing was stored after the end of 'keys'" — is exactly what a gate that cannot fire looks like. The twins now pass the strides explicitly, and `scripts/test.sh --validate` still reports 13 violations from 11 twins and none from a real kernel.
- **A half-written accessor** in the first `ChatTranscriptEntry` (the decode-step count) was caught by the report test before the chapter was written.
- **A cold comparison made the suite 16 seconds slower** until it compared one token instead of a whole reply; the test now pays for one cold prefill rather than seven cold recomputes.

M14 adds a streaming interactive companion, `swiftinfer repl`, on the same `ChatConversation`; chapter 13 covers it.

## Not covered yet

- An F16 KV cache (P028) was optional and is not built; the cache is F32 (D7).
- Contexts above 4,096 positions on Metal (the online softmax of P019), and any cache eviction or paging (P026 to P028).
- Jinja at runtime: the presets are hard-coded (D-4). A model whose template differs needs a new case and a new golden.
- The server (M11) will reuse `ChatConversation`'s messages and `GenerationSession`'s prefix reuse; M6 is its prerequisite.

## Read the code in this order

1. `Tokenizer/ChatPreset.swift`: the rules and why control tokens go in by ID.
2. `Session/ChatSession.swift`: one turn, and the reply appended as text.
3. `Session/GenerationSession.swift`: `prefill` and `commonPrefixLength`, then `recompute`.
4. `KV/KVLayout.swift` and `Shaders/Attention.metal`: the three strides and the two orders.
5. `Session/AblationReport.swift`: what was measured and what was not.
6. `Tests/SwiftInferTests/ChatPresetTests.swift`: the golden file is the template's answer.
