# 07 · A mixture of experts, on the CPU

OLMoE-1B-7B is the first model here whose feed-forward is not one network but **64**, of which each token uses **8**. That is what makes a 7.36 GB file readable at all on one machine: a token reads the router, its eight chosen experts, and no more, about 1.26 GB instead of 7.36. M7 builds that on the CPU, where the routing can be read, tested and compared with llama.cpp before M8 puts it on the GPU.

**Course lessons:** none directly — `grep` finds no "MoE" in the course. It adapts P008 (SwiGLU) and P035 (the decoder block); the architecture's own rules are plan section 4.4, read from llama.cpp's `build_moe_ffn` and `models/olmoe.cpp`.

## What exists after M7

| Path | What it is |
| --- | --- |
| `Model/ArchSpec.swift` | `olmoe`: NEOX RoPE, whole-vector QK-norm, softmax router, no renormalization of the top-k weights. |
| `Model/ModelConfig.swift` | `expert_count`, `expert_used_count`, optional expert width and weight scale; a dense file that carries them is refused. |
| `Model/ModelWeights.swift` | `LayerWeights` now has a `FeedForwardWeights` enum (`dense` or `moe`) and optional QK-norm vectors; the router must be F32, and the three expert tensors must be 3-D with the router's count. |
| `GGUF/TensorInfo.swift` | `expertSlab(e)`: a 2-D view of one expert of a 3-D tensor, with no bytes moved (plan C2). |
| `CPU/CPUMoE.swift` | The routing and the expert computation: softmax over all 64, top-k by (probability, id), each expert's SwiGLU through its slab, weighted combine. `MoERoute` is what the trace sees. |
| `CPU/CPUModel.swift` | Whole-vector QK-norm before RoPE, the MoE branch, and `onMoE` for `--trace-moe`; three new captures (`ffn_moe_topk`, `ffn_moe_weights`, `ffn_moe_out`). |
| `Session/GenerateReport.swift` | `--trace-moe`: one line per layer and position, then an expert-usage histogram. |
| `scripts/gen-olmoe-goldens.py`, `Fixtures/olmoe-goldens.json` | llama.cpp's prompt IDs, last-position logits, noise floor and eight greedy tokens for two prompts. |
| `Tests/.../MoETests.swift`, `MoEGoldenTests.swift` | Routing by hand, tiny models against the Double reference, slab coverage, metadata refusals, the Metal refusal, the trace, the traffic model, and the real file. |

## Try it

```sh
swift build -c release
scripts/fetch-models.sh get olmoe-q8                      # 6.9 GiB, SHA-256 verified (resumes after a dropped stream)
.build/release/swiftinfer inspect models/olmoe-1b-7b-0924-instruct-q8_0.gguf
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf \
  --prompt "The capital of France is" --max-tokens 8
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf \
  --prompt "The capital of France is" --max-tokens 2 --ctx 16 --trace-moe
```

The generation on this machine, release build, CPU (the text goes to standard output, the report to standard error):

```text
 Paris.

The currency of France
```

```text
model         olmoe-1b-7b-0924-instruct-q8_0.gguf (olmoe, 16 blocks, separate output head)
backend       cpu: the readable reference implementation, which favors clarity over speed
load          65 ms (the weights stay memory-mapped: pages are read as they are first used)
KV cache      64 positions, 16.0 MiB (256.0 KiB per position)
prompt        5 tokens
cache         on: 0 prompt tokens reused, 5 prefilled (plan 7.9)
prefill       5 tokens in 0.70 s (7.2 tokens/s)
decode        7 steps in 0.95 s (7.3 tokens/s)
finish        length after 8 generated tokens
cache reads   [modeled] 15.8 MiB over 7 steps, 256.0 KiB per cached position
sampling      greedy
```

**About 7 tokens per second, where the plan expected about one.** The CPU oracle is not fast; it is correct and readable, and at this size it is still quick enough to check a routing decision per layer. The traffic model is the reason it is not much slower: a token reads 1.259 GB, not the whole 7.36 GB file.

## One block

```text
x ─► RMSNorm(attn_norm) ─► Wq, Wk, Wv ─► RMSNorm over the whole Q and K vectors
                                              (attn_q_norm / attn_k_norm, plan C7)
   ─► NEOX RoPE ─► append K,V ─► attention over the cache ─► Wo ─► x + Wo a
x ─► RMSNorm(ffn_norm) ─► router W (F32) ─► softmax over 64 ─► top 8 by (probability, id)
   ─► for each chosen expert e: y_e = Wdown[e] · (silu(Wgate[e] · x) * (Wup[e] · x))
   ─► out = Σ prob[e] · y_e ─► x + out
```

Two differences from the dense model matter. The QK-norm is a full RMSNorm with a weight of 2,048 features, applied **before** the vector is reshaped into 16 heads of 128; that is what llama.cpp's `olmoe` graph does, and a per-head weight would be a different model. The FFN is the router plus eight experts, and the weights are the **softmax probabilities over all 64**, not renormalized over the chosen eight: llama.cpp passes `norm_w = false` for this architecture, so the eight weights add up to less than one. The ledger in plan 4.4 is the source; a tiny model checks the rule.

The expert tensors are 3-D: `ffn_gate_exps.weight` is `[2048, 1024, 64]` — 64 slabs of a 1024×2048 matrix. `TensorInfo.expertSlab(e)` returns the 2-D view that starts at that expert's first row, and the GEMV reads it through the same path as a dense matrix. Nothing is copied, and a test proves the slabs cover the tensor exactly once and decode to the same bytes.

## The routing is observable

`--trace-moe` prints every decision (the output goes to standard error, after the text, so standard output stays clean):

```text
position 0, layer 0: experts [29,43,11,21,56,15,39,9] weights [0.0831,0.0528,0.0393,0.0365,0.0341,0.0335,0.0300,0.0296]
...
expert usage over 16 routing decisions (128 selections):
  expert  0:      3 selections ( 2.34%)
  ...
```

The histogram is the check that the router is not collapsing onto a few experts; the harness's own tests require eight **distinct** ids, an order that matches the probabilities, and the lowest id first among equal probabilities.

## The goldens and what they promise

Two prompts of the real file are compared with llama.cpp's CPU backend, F32 cache and no flash attention:

- the **prompt IDs** are `llama-tokenize`'s;
- the **top three** logits at the last prompt position are the same tokens in the same order;
- the **gap** from the leader to each of its five candidates differs by at most 0.087 and 0.173 logits, while llama.cpp's own F16-cache configuration differs from its reference by up to **0.229 and 0.518**;
- the first **eight greedy tokens** are identical, token for token.

Ranks four to ten are **not** a criterion: both prompts swap candidates there that are hundredths of a logit apart, and llama.cpp's own cache type swaps them too. The golden file keeps the ten for the record; the test holds the three and the gaps. That is the M4 lesson applied again: compare ranks and gaps against a measured noise floor, never promise bit equality (C11, R3).

## How the tests prove it

M7 adds 10 tests in 2 suites, and the full suite is 471 tests in 47 suites.

- **`MoETests`** (8): routing by hand (softmax, the four-way tie, renormalization and scale, NaN and bad-k errors); three tiny `olmoe` models against the extended Double reference (GQA and MHA, F32 and Q8_0, top-1 and top-3) within 1e-4 at every position; expert slabs against the whole tensor; metadata refusals (missing counts, used > count, a renormalizing file, a dense file with experts); the router-only-F32 rule; the Metal refusal; the trace's contents and histogram; the real header's 1.259 GB traffic.
- **`MoEGoldenTests`** (2, the full file): the golden file's shape, and the two prompts above.

Every number that could be a coincidence is held against a different implementation: the tiny models against a Double transformer written in the test target, the real model against llama.cpp, and the slabs against the tensor's own bytes. The tests that need the 7.36 GB file skip with a visible message without it.

## What went wrong on the way

- **The download was the first real use of `fetch-models.sh`.** The CDN closed HTTP/2 streams repeatedly (curl error 18) and one stalled stream waited an hour. The script now uses HTTP/1.1, aborts a stream below 100 KB/s for 30 seconds, and resumes with `--continue-at -`; the SHA-256 matched Appendix A after six resumed attempts. The full file is 7,359,943,136 bytes.
- **A reference-transformer change made an M4 test ten times slower.** The new slab method replaced the whole-matrix path with a per-row loop in the test target, which is not compiled with `-O`; a 49,152-row output head over ten positions is minutes of unoptimized Swift. The whole-tensor case uses the library's optimized GEMV again; only the tiny expert slabs take the per-row path.
- **The top-ten order was the wrong criterion.** Both prompts agreed on the top three and on all eight greedy tokens, but ranks 4 to 10 swapped near-ties. The test now holds the top three and the leader gaps against the noise floor, and the guide says so.
- **A first query of the golden file misread llama-server's list**: with `n_predict = 8` and no EOS, it returns eight steps, not nine; the test now expects one step per sampled token.

## Not covered yet

- MoE on Metal: M8 (QK-norm and NEOX kernels, an indirect expert GEMV, the routing trace). `MetalModel` refuses a MoE file today and says so.
- An expert cache, shared experts, grouped gating, and token-grouped prefill (plan 7.7 says why a MoE prefill groups by expert; this engine prefills one token at a time).
- Q4_0 and Q6_K, so the 3.7 GiB OLMoE file can run; that is M9.
- Speed: about 7 tokens per second on the CPU; M8 measures the GPU against the section 10 ceiling.

## Read the code in this order

1. `Model/ArchSpec.swift` and `Model/ModelConfig.swift`: what `olmoe` changes.
2. `Model/ModelWeights.swift`: the router, the 3-D tensors, the QK-norm vectors.
3. `GGUF/TensorInfo.swift`: `expertSlab`, and plan C2 for why rows are numbered across slabs.
4. `CPU/CPUMoE.swift`: the whole recipe, routing first.
5. `CPU/CPUModel.swift`: where the QK-norm and the MoE branch sit in a step.
6. `Tests/SwiftInferTests/MoETests.swift`: the hand cases, and what "the same routing" means.
7. `Tests/SwiftInferTests/MoEGoldenTests.swift`: what llama.cpp promises and what it does not.
