# 08 · The mixture of experts on the GPU

M8 is the cut line: OLMoE now runs on Metal, and the engine has done the whole original request — a GGUF file, a tokenizer, a KV cache, a dense model and a mixture-of-experts model, each on a readable CPU oracle and on GPU kernels that are held to it. The interesting part is not that the GPU is faster. It is that a routing decision made **on the GPU** can be shown to match the CPU's exactly, while the model is still one command buffer per token.

**Course lessons:** none for MoE (as in M7); the kernels are P004 (GEMV), P010 (RMSNorm) and P015 (RoPE) applied to a new structure. Plan sections 4.4, 7.7, 7.8 and decision D8.

## What M8 adds

| Path | What it is |
| --- | --- |
| `Shaders/MoE.metal` | `moe_router_topk` (softmax and top-k), `moe_combine`, and `gemv_{f32,f16,bf16,q8_0}_experts`, the dense GEMV with the expert id read on the GPU. |
| `Metal/StepEncoder.swift` | The Swift side of those kernels, a UInt32 capture for the ids, and buffer-offset binding for a layer's slot. |
| `Metal/ScratchPlan.swift` | `qn`, `kn`, the router logits, one ids and one weights buffer for every layer, and the expert hidden/output slots. |
| `Metal/MetalModel.swift` | The MoE path: whole-vector QK-norm, NEOX RoPE, router, eight experts, combine; `onMoE` for the trace. |
| `Metal/KernelParity.swift` | Three new checks, and the four expert formats in the standard suite (36 checks). |
| `Tests/.../MetalModelTests.swift` | Tiny `olmoe` captures with exact ids, and 32 greedy tokens. |
| `Tests/.../MoEGoldenTests.swift` | OLMoE's 32 greedy tokens on the GPU against the CPU. |
| `Tests/.../Support/TwinKernels.swift` | Three validation twins: the router, the combine, and the expert GEMV. |

## Try it

```sh
swift build -c release
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q8_0.gguf \
  --prompt "The capital of France is" --max-tokens 8 --backend metal
.build/release/swiftinfer bench models/olmoe-1b-7b-0924-instruct-q8_0.gguf --tokens 64
.build/release/swiftinfer check models/olmoe-1b-7b-0924-instruct-q8_0.gguf   # 36 kernels, then the whole model capture by capture
```

The model prints the same text as the CPU backend. `bench` on this machine (release, M2 Max, 4-token prompt, 64 greedy tokens, the machine not idle):

```text
decode        [measured] 64 steps in 0.764 s = 83.8 tokens/s; per token mean 11.94 ms, ... fastest 11.55 ms, slowest 12.91 ms
per token     [measured] GPU busy 11.41 ms (the GPU's own clock); encoding on the CPU 0.23 ms; commit to completion 11.69 ms, of which 0.28 ms is not GPU work

weights       [modeled from the tensor sizes in the file] 1259.2 MB read per token
KV traffic    [modeled] 256.0 KiB per cached position; 9.7 MB at the mean context of 37 positions
bandwidth     [modeled bytes / measured GPU time] 111 GB/s achieved
probe         [measured] streaming read: best 365 GB/s, mean 357 GB/s
ceiling       [modeled] 287 tokens/s: the modeled bytes at the probe's best bandwidth; measured decode is 29% of it

parity        PASS: the first 4 prompt tokens against the CPU model: all 716 captures of 4 positions are within tolerance; the closest is ffn_norm-7 at position 2, 0.035 of the allowance
```

**83.8 tokens/s is not the 100 the plan hoped for**, and it is 29% of what the memory allows. The hypothesis is falsified by a small margin, for the same reason as M5's dense model: the GEMV is the readable baseline (one weight per lane per step), and nothing has been profiled. M9 owns the experiment; this chapter reports what was measured.

## One token through the GPU

The dense step of M5 is unchanged; the MoE step adds three things:

```text
per layer:
  rmsnorm attn_norm ─► Wq, Wk, Wv ─► rmsnorm over the whole Q (qn) and K (kn)
                        ─► rope_neox(qn), rope_neox(kn) ─► kv_append ─► attention ─► Wo ─► +x
  rmsnorm ffn_norm ─► gemv router (F32) ─► moe_router_topk ─► ids, weights (per-layer slots)
  for each of the 8 slots: gemv_*_experts gate, up ─► swiglu ─► gemv_*_experts down
  ─► moe_combine ─► +x
```

Everything is encoded into **one command buffer** as before. The expert id never returns to the CPU: the router writes ids into a buffer, and each expert GEMV reads `ids[slot]` and adds `id × slabBytes` to the weight pointer. That is decision D8, and it is what keeps the step at one command buffer instead of sixteen waiting points.

The whole-vector QK-norm reuses the `rmsnorm` kernel into `qn`/`kn` buffers, because a norm's output must not be its input in that kernel. NEOX RoPE is the M5 kernel; the shapes are 16 query and 16 KV heads of 128 features, so `rope_neox` rotates all 128 with half-offset pairs.

The Q8_0 expert kernel takes the slab in **bytes**; the FP variants were cast through `uchar *` after the first version advanced a `float *` by a byte count and read zeros. That is the kind of bug the kernel parity checks exist for.

## Routing, exactly

`moe_router_topk` is one thread. It computes the softmax over 64 experts in threadgroup memory (host-sized, so the k-th round does not recompute the exponentials), then eight rounds of arg-max with a strict comparison scanning upwards, which gives the lowest expert id on a tie — the same rule as `cpuRoute`. Renormalization is off for olmoe, and the optional scale is applied after it, in the CPU's order.

The result is checked twice. The kernel check compares ids and weights with the CPU's route on random logits, including a 4-expert case with renormalization and a scale. The model check runs three tiny `olmoe` models through both backends **in capture mode** and requires `ffn_moe_topk` to be **exactly equal** and `ffn_moe_weights` within **1e-5**, while every other capture stays inside the calibrated tolerance. Then 32 greedy tokens from each model must be the CPU's, and on the real file 32 greedy tokens are compared the same way.

The trace is read after the one command buffer completes, from the per-layer slots of the ids and weights buffers; `MoERoute.probabilities` is empty on the GPU because the router logits are not kept per layer, and `--trace-moe` prints the ids and weights either way.

## How the tests prove it

M8 adds three tests and raises the kernel and validation counts:

- **`MetalModelTests/moeCapturesMatch`** (3 shapes): every capture equals the CPU's, ids exactly, weights within 1e-5.
- **`MetalModelTests/moeGreedy`** (3 shapes): 32 greedy tokens equal the CPU's.
- **`MoEGoldenTests/metalGreedy`**: the real OLMoE, 32 tokens on the GPU against the CPU (9 seconds).
- **Kernel suite:** 36 checks, including two routers (plain and renormalized/scaled), the four expert formats, and the combine.
- **Validation twins:** 14 now, and the gate reports 17 violations, all from them and none from a real kernel. The twin text rule allows the router's "only thread 0" guard to stay: its twin goes out of bounds by forging `usedCount`, not by removing that guard.
- **Shader lint:** 24 kernels, 557 lines, `-Wall -Wextra -Werror`.

The full suite is **474 tests in 47 suites**, green on both toolchains.

## What went wrong on the way

- **FP expert GEMVs read zeros.** `weights + base` advanced a `float *` by `base` elements, not bytes; Q8_0's pointer is `uchar *`, so it was the only one that worked, which made the bug look format-specific. The fix casts through `uchar *`.
- **The router applied the scale before renormalizing**, so a check with `renormalize: true, scale: 3` differed by exactly the scale. The kernel now follows `cpuRoute`'s order.
- **The validation gate aborted once** because a twin passed the slab offset as a 4-byte count to a kernel that reads a 64-bit constant; the twin launcher gained a `.long` argument.
- **The combine twin forged `count`** instead of the grid, so the *real* kernel stored past the buffer too; it now asks for more threads, which is what its guard protects.
- **The Q4_0 refusal** now names `ffn_gate` rather than `attn_q`: the dense feed-forward is bound before the layer is assembled, and the test accepts any tensor of the block.

## The initiative is complete

The five acceptance items of section 1 are met: SmolLM2 and OLMoE run end to end on Metal; the KV cache is on by default with a measured ablation; MoE routing is observable and exact; there are no dependencies and the import allow-list holds; and every kernel has a CPU oracle and a parity test. M9 (performance and Q4_0/Q6_K) and M10 (docs and the capstone report) are the optional continuation; M11 and M12 are the server extension.

## Read the code in this order

1. `Shaders/MoE.metal`: the router, the indirect GEMV and the combine.
2. `Metal/MetalModel.swift`, the MoE branch of `encode`.
3. `Metal/StepEncoder.swift`: `moeRouterTopK`, `gemvExperts`, `moeCombine`.
4. `Metal/ScratchPlan.swift`: the per-layer id and weight slots.
5. `Tests/SwiftInferTests/MetalModelTests.swift`: the exact-id capture test.
6. `Tests/SwiftInferTests/Support/TwinKernels.swift`: the three new twins.
