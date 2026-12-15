# 12 · Continuous batching

A decode step reads every weight matrix to do one token's arithmetic. On a small model the GPU is therefore mostly waiting for weights, not computing; a pass that multiplies those same weights by several tokens at once costs little more than one token. M13 turns that into **continuous batching**: several requests share a forward pass, each in its own KV cache slot, while new requests join and finished ones leave at any step.

The course's batch-scheduling lesson is [P045], with the GEMM and memory-planning ideas from [P005] and [P041]. The plan's design is section 7.12 and decisions D18 (the batch contract) and D19 (one engine thread and a mailbox).

## What exists

| Path | What it is |
| --- | --- |
| `Session/BatchBackend.swift` | `BatchItem`, `BatchDecoderBackend` (`stepBatch`), `BatchValidation` — the contract every backend obeys. |
| `KV/KVLayout.swift`, `KV/MetalKVCache.swift` | The cache becomes `[slot][layer][kvHead][position][headDim]`; each slot has its own length. |
| `CPU/CPUBatchModel.swift` | The oracle: one `CPUModel` per slot, each token run through its slot's single-token step; rolls a failed batch back. |
| `Shaders/Batch.metal`, `Shaders/BatchGemv.metal` | 24 batch kernels; each row uses its single-token kernel's arithmetic, in the same order. |
| `Metal/StepEncoder+Batch.swift`, `Metal/MetalModel+Batch.swift`, `Metal/BatchScratch.swift` | One command buffer for a whole batch; dispatch count independent of batch size; scratch allocated on first use. |
| `Session/BatchScheduler.swift` | Continuous batching: admit, compose, run, consume; FIFO queue, prefix reuse across slots, prefill chunks, retries, cancellation. |
| `Server/EngineLoop.swift`, `Server/EngineHost.swift` | One engine thread and per-request tickets; the server's connection threads submit and wait, and never block model work. |
| `Session/BatchBenchReport.swift` | `bench --batch`: decode throughput by batch size, parity against the solo run, prefill in chunks. |
| `Tests/.../Batch*Tests.swift`, `EngineHostTests.swift` | The evidence: slots, oracle, kernels, GPU step, real models, scheduler, engine thread. |

## The contract: a batch is a list of items

A batch is a list of `BatchItem`:

```swift
BatchItem(slot: 2, token: 1350, position: 17, wantsLogits: true)
```

- `slot` chooses one sequence's KV cache; slots never read or write each other.
- `position` is where the token goes in that sequence. Within one batch the tokens of a slot must be consecutive and start at the slot's cached length.
- `wantsLogits` says whether the caller needs this row's logits. A decode token does; of a prompt chunk only its last token does, so the output head (the largest matrix of a small model) runs only for the rows that need it.

`BatchValidation.check` runs before any GPU or CPU work and refuses an empty batch, more items than `maxBatchSize`, a bad token or slot, a gap or repeat in a slot's positions, and a position past capacity. A refused batch does no work; a batch that fails half way leaves every slot as it was. On the GPU the cache lengths move only after the command buffer has completed; on the CPU the touched slots are truncated back.

The one invariant that makes batching testable is:

> **A sequence's logits do not depend on what else is in the batch.**

The Metal kernels copy the single-token kernel's loops, thread counts and reduction order, so the invariant holds **bit for bit** (`==`), not just within tolerance. The CPU oracle agrees within the usual `1e-4`.

## The forward pass

`MetalModel.stepBatch` allocates `BatchScratch` once (on the first batch), writes the item records and each item's RoPE angles, then encodes one command buffer:

1. `embed_row_*_batch`: row `i` is the embedding of `items[i].token`.
2. For every layer: batched RMSNorm, tiled Q/K/V GEMV, optional batched QK-norm, batched RoPE (each item's own position), `kv_append_batch` (the whole batch before attention reads it), `attention_batch` (each item sees only its own slot's first `position + 1` entries), batched output GEMV and residual.
3. Dense feed-forward: batched gate/up GEMV, `swiglu`, batched down GEMV and residual.
4. MoE feed-forward: one router GEMV and top-k for all items, one gate and up GEMV for all `batch × used` pairs, one SwiGLU, one down GEMV, one combine and residual.
5. `gather_rows` packs the rows whose `wantsLogits` is true, then final norm and output head run on those rows alone.

Dispatch counts stay constant with batch size: `1 + 16·L + 3` for a dense model, where the single-token step is `1 + 16·L + 2` (the extra dispatch is `gather_rows`). That matters most on a small model, where a token's 483 dispatches are a noticeable share of its time.

### The tiled GEMV and its function constant

`gemv_*_batch` is the GEMV with a small number of vectors in registers per lane. The tile is a **function constant** (`GEMV_TILE` in `Common.metal`), built for 1, 2, 4 and 8 vectors:

```swift
let pipeline = try context.pipeline("gemv_q8_0_batch", constant: UInt32(tile))
```

The compiler specializes the kernel for the tile, so the loops unroll, the accumulators stay in registers, and a batch of one costs what the single-token GEMV costs. A variable tile was measured two to three times slower at a batch of one. The grid is `(ceil(rows / 4), ceil(batch / tile))`: a batch wider than 8 gets more threadgroups in y and reads the weights once per tile (still one dispatch). A ragged last tile repeats the batch's last vector for the missing lanes and stores nothing for them. Metal refuses to build a pipeline from a kernel with a function constant unless it is made through `makeFunction(name:constantValues:)`; `MetalContext` does that even when the value set is empty, and its tests check the cache keyed by `(name, value)`.

The validation twins and `MetalContext.pipeline(_:)` build the kernel without a constant, so `GEMV_TILE` defaults to `GEMV_BATCH_MAX` (8).

## The KV cache with slots

`KVLayout` gains `slotCount` (default 1), `slotStride = layers × layerStride` and `bytesPerSlot`. The offset of `(slot, layer, head, position)` is

```text
slot · slotStride + layer · layerStride + head · headStride + position · positionStride
```

`MetalKVCache` stores one length per slot; `step`, `length` and `truncate(to:)` are the slot-0 path used by M4 to M12, while `length(slot:)`, `truncate(slot:to:)` and `commitAppend(slot:count:)` serve batches. The budget is printed at start-up: `slots × 2 · L · T · Hkv · dh · 4` bytes. SmolLM2 is 45 KiB per position per slot; OLMoE is 256 KiB, so four slots of 4,096 positions are 4 GiB. Slots are fixed runs of positions, not pages: the memory is predictable and reserved up front.

## The oracle: CPUBatchModel

`CPUBatchModel` owns one `CPUModel` (and one-slot cache) per slot. `stepBatch` validates the whole batch, then runs each item through its slot's `CPUModel.step(token:position:computeLogits:)` in batch order. A token that wants no logits stops before the output head; `CPUModel.step` gained that `computeLogits` parameter. If a step fails half way, the slots that already moved are truncated back to their starting lengths. There is no batched arithmetic on the CPU to get wrong; its job is to make every scheduling and slot rule provable and to be the tolerance oracle for the GPU.

## The continuous-batching scheduler

`BatchScheduler` owns no model code. One `step()` is one forward pass:

1. **Admit.** Queued requests take free slots, first come first served. A free slot keeps the tokens its last sequence left in its cache, so the scheduler picks the free slot sharing the longest common prefix with the new prompt (the longest-idle slot if none shares anything). It cuts that slot and its cache back to the prefix (never the whole prompt: the last prompt token always runs so its logits exist) and marks the rest of the prompt for prefill.
2. **Compose.** Every decoding sequence contributes its one pending token first. The room left in the token budget (`min(maxBatchTokens, backend.maxBatchSize)`) goes to prefilling sequences in arrival order, at most `prefillChunk` tokens each. The budget must be at least the number of slots, so a decoding sequence is never starved by a long prompt. A request's prefill is thus split into chunks that share passes with the others' decode tokens.
3. **Run.** One `stepBatch`. If the whole batch fails, each sequence's span is retried alone: the backend's rollback guarantee means only the sequence whose own data fails ends with the error, and the others finish exactly as they would alone.
4. **Consume.** Each sequence with logits samples with its own seeded `Sampler`, streams text through its own `StreamingDecoder`, and ends on EOS, on its token limit, on a full slot, or when its callback returns false — in the same order as `GenerationSession` (callback before the final token-limit check). Any other token becomes the next step's decode token. New slots are taken by queued requests at the next step.

Every request therefore produces the tokens, text, finish reason, cached-token count and decode-step count that `GenerationSession` would produce for it alone, whatever slots, budget, chunk size or arrival order. That is checked against `GenerationSession` on tiny CPU and GPU models with random workloads (prompts, limits, sampling, cancellations, failures) and on SmolLM2/OLMoE.

## One engine thread and tickets

`BatchScheduler` is not thread-safe; the server has a thread per connection. `EngineLoop` joins them:

```text
connection thread                         engine thread
submit(request) ---- inbox -------------> scheduler.submit
                                           loop: scheduler.step()   one pass for all running requests
collect() <--------- ticket -------------- each sampled token (callback only appends)
collect() <--------- ticket -------------- the outcome
cancel(ticket) ----- inbox -------------> scheduler.cancel
```

`EngineHost.generate` renders the prompt, submits a `GenerationRequest`, and loops on `ticket.collect()`, calling `onText` on the calling thread for each piece. A reader that returns false or throws cancels the ticket. Because the engine runs ahead of a slow reader by design, its own result may hold more tokens than the reader consumed; `EngineHost` cuts the result at the consumed count, sets `.cancelled`, and re-decodes the kept tokens so `text` and `trailingText` are exactly what the reader saw. A stuck reader blocks only its own connection thread; its unread pieces sit in its ticket, bounded by the request's token limit. `EngineHost.deinit` stops the engine and releases the model before returning. `EngineStatistics` publishes submitted, steps, tokens, peak sequences/tokens and queue counts for tests and logs.

The server flags:

- `--slots N`: requests that run at once. Default 4 on Metal, 1 on the CPU. The KV cache is `slots × --ctx` positions.
- `--batch-tokens N`: most tokens in one forward pass. Default 32, or the slots if more; it must be at least the slots.
- `--prefill-chunk N`: most prompt tokens of one request per forward pass. Default 16. A long prompt is chunked so it does not stall the requests already decoding.

With one slot the behavior is the old server: requests run one after another. With four slots on Metal, requests that arrive together share passes; requests beyond the slots wait in the scheduler's FIFO queue.

## Measuring it: `bench --batch`

```sh
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf \
    --batch 1,2,4,8,16 --tokens 64 --prefill-tokens 128
```

The report has three parts:

1. **Decode table.** One single-token baseline and one row per B: pass time, dispatches, GPU busy, batch tokens/s, per-sequence tokens/s, speedup, and modeled bandwidth (`TrafficModel.bytesPerBatchStep`). The traffic model shares non-expert weights across a tile of 8 vectors, counts each token's own experts (the kernels do not group tokens by expert), and adds each sequence's KV context. Measured and modeled are labeled apart.
2. **Parity check.** Every sequence of every batch generated, token for token, what it generates alone through the single-token `step`.
3. **Prefill.** One prompt run one token per pass (the session's way) against chunks of 4, 16 and 32; the last token's logits must be bit-for-bit equal to the single-token path's.

Measured on this machine (release build, M2 Max, machine not idle, forward pass only; greedy choice and scheduler excluded):

| Model | Single | B=2 | B=4 | B=8 | B=16 |
| --- | --- | --- | --- | --- | --- |
| SmolLM2 Q8_0 (tok/s total) | 359 | 674 (1.87×) | 1,165 (3.24×) | 1,660 (4.62×) | 2,114 (5.88×) |
| SmolLM2 per sequence | 359 | 337 | 291 | 208 | 132 |
| OLMoE Q8_0 total | 120 | 207 (1.71×) | 238 (1.97×) | 196 (1.62×) | 197 (1.63×) |
| OLMoE Q4_0/Q6_K total | 120 | 201 (1.67×) | 227 (1.89×) | 157 (1.30×) | 179 (1.48×) |

SmolLM2 prefill of 128 tokens: 389 ms one token per pass (329 tok/s), 108 ms in chunks of 4, 48.7 ms in chunks of 16 (2,626 tok/s, 8.0×), 39.2 ms in chunks of 32 (3,269 tok/s, 9.9×), with the last logits bit-identical at every chunk size. OLMoE prefill of 64 tokens: Q8_0 112 tok/s one by one to 222 in chunks of 32 (2.0×); Q4_0 86 to 184–194 (2.1–2.3×). The parity row passes for every batch size on all three models.

The dense model keeps gaining with B while per-sequence throughput falls: a batch of 16 is 5.9× the single-token rate, not 16×, because the 8-vector tile re-reads the non-expert weights for the second tile and the kernel is no longer purely bandwidth-bound. OLMoE gains less (1.6–2.0×) because its expert GEMVs run per `(item, expert)` pair: two tokens that choose the same expert read its slab twice, and the expert matrices dominate the bytes. The CPU batch path is sequential and stays at 32–33 tok/s, as expected for an oracle.

## How the tests prove it

- **KV slots and CPU batch (`BatchBackendTests`, 11):** slot offsets cover the allocation exactly, offsets/budgets are multiplicative, truncating one slot leaves the others, every row of a batch equals the solo logits bit for bit on five tiny models (dense, Q8_0, MQA/tied, partial RoPE, MoE), `wantsLogits` selects rows without changing the cache, refused batches are typed and harmless, a failed batch is rolled back in every slot it touched, `--trace-moe` sees every slot, and the CPU budget is the sum of the slots.
- **Batch kernels (`MetalBatchKernelTests`, 16):** host constants equal the shader's, ragged GEMV rows equal the single-vector kernel bit for bit at batch sizes 1 to 24, a batched GEMV writes only its rows, the tile policy and each tile's specialized pipeline are checked directly, every format's embedding/RMSNorm/RoPE/attention/expert GEMV/router/combine equals the single-token kernel row by row, and `kv_append_batch`/`gather_rows` are exact.
- **GPU batch step (`MetalBatchTests`, 12):** every row of every batch equals `step` bit for bit on dense, quantized, GQA/MQA/tied/partial-RoPE and MoE tiny models; chunks of 1, 2, 3, 5, 8, 16 then decode; slot 0 shared with `step`; truncation and reuse leak nothing; `--trace-moe` matches; one command buffer and fixed dispatch counts; refusals typed and harmless; the 4,096-position limit.
- **Real models (`MetalRealBatchTests`, 11, skipped without files):** the same row equality on SmolLM2 Q8_0, OLMoE Q8_0 and OLMoE Q4_0/Q6_K, including wide batches that use every GEMV tile and ragged tiles, chunked prefill, and four prompts over three slots ending as the session ends each alone.
- **Scheduler (`BatchSchedulerTests`, 14):** finish reasons and cancellation order against the session's rules; composition order (decode first, prefill chunks by arrival, budget never exceeded, decode never starved); FIFO queue and prefix reuse across slots; failed-batch retry isolation; and random concurrent workloads on CPU and Metal tiny models compared request by request with `GenerationSession` in tokens, text, finish reason and counts.
- **Engine thread (`EngineHostTests`, 12):** pieces in order and counters; limits and typed refusals; a reader stopping after k = 1, 2, 5, 9, 40 tokens (slow reader too) gets the session's cut result; a broken reader's error and slot reuse; concurrent callers with 1 and 3 slots; three requests sharing one pass; queueing; a stuck reader not blocking another request; failure isolation; shutdown releases the model; construction errors.
- **Server (`ServerTests`, 12):** the two M13 tests add four concurrent connections over three slots getting their solo replies, and a stop string cutting the reply with `finish_reason: "stop"` and fewer tokens. `curl` against a live 2-slot Metal server answered two concurrent chat requests in 69 and 72 ms.

`swiftinfer check` runs 84 kernel checks (40 single-token + 44 batch), the shader lint compiles 52 kernels / 1,575 lines, and `scripts/test.sh --validate` reports 22 out-of-bounds reports from 19 twins, none from a real kernel. The full suite is **560 tests in 58 suites**.

## Limitations, explicitly

- **No paged or ring KV cache.** Each slot reserves `--ctx` positions; the memory cost of `--slots` is linear. Lowering `--ctx` is the way to fit more slots.
- **No token-grouped expert batching.** MoE expert GEMVs are per `(item, expert)` pair; grouping tokens by expert (sorting them, then scattering back) is the natural next step for MoE prefill.
- **The GEMV tile stops at 8 vectors**, and a wider batch re-reads the non-expert weights per tile. There is no true multi-row-per-simdgroup GEMM yet (the open M9 step and P005).
- **The CPU batch backend is sequential.** It exists to be the oracle and to make scheduling testable, not fast.
- **The CLI's single-sequence session still prefills one token per pass.** Only the batch scheduler (the server) and `bench --batch` chunk prefill.
- **The scheduler queue has no separate `--max-waiting` 503.** Connections are bounded at 64, and requests beyond the slots wait in a FIFO queue. The KV cache and model still live in one engine thread, which is the point: no per-request cache.
- **A batch wider than the model's `maxBatch` is refused** (`--batch-tokens` is capped at the backend's `maxBatch`, and must be at least the slots).
- **The server is still a local development server**: no TLS, no keep-alive, no hardened parser (chapter 10).

## Read the code in this order

1. `BatchBackend.swift`: `BatchItem`, the protocol, `BatchValidation.check`.
2. `KVLayout.swift`: slots, strides and the budget; then `MetalKVCache.swift`.
3. `CPUBatchModel.swift`: the sequential oracle and rollback.
4. `Shaders/Batch.metal` and `Common.metal` (`BatchItem`, `GEMV_TILE`), then `BatchGemv.metal`; `StepEncoder+Batch.swift` shows the grids and argument order.
5. `MetalModel+Batch.swift` and `BatchScratch.swift`: the batched forward pass, one command buffer, trace rows.
6. `BatchScheduler.swift`: admit, compose, run, consume.
7. `EngineLoop.swift` and `EngineHost.swift`: the mailbox, tickets, cutting a stopped result.
8. `BatchBenchReport.swift`: what `bench --batch` measures.
9. `BatchBackendTests.swift`, `BatchSchedulerTests.swift`, `MetalBatchKernelTests.swift`, `MetalBatchTests.swift`, `EngineHostTests.swift`: the evidence in the order it builds.
