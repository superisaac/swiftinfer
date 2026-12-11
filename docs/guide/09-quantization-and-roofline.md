# 09 · Q4_0, Q6_K and the GEMV roofline

M9 asks two questions with one shape. Can the engine run the **3.66 GiB** OLMoE file, whose matrices are Q4_0 and whose output head is the one Q6_K tensor of the mix? And how close does the matrix-vector product, which is most of a decode step, come to the memory bandwidth? The first is answered by running the file; the second by a measurement that does not go through the model at all.

**Course lessons:** P029 to P034 (quantization formats and error propagation) for the layouts; P006 (roofline) and P044 (profiling) for the measurement. Plan sections C4, C5, C10 and M9.

## What M9 adds

| Path | What it is |
| --- | --- |
| `Formats/RowDecoding.swift` | The CPU Q6_K decoder and dot product, from llama.cpp's `dequantize_row_q6_K`. Q4_0 was already there from M2. |
| `Shaders/Embed.metal` | `embed_row_q4_0`. |
| `Shaders/Quantized.metal` | `gemv_q4_0`, `gemv_q6_K`, `gemv_q4_0_experts`; the Q8_0/F32 GEMVs in `Gemv.metal` and `MoE.metal` were vectorized. |
| `Metal/KernelParity.swift` | The Q4_0 embedding and GEMVs, the Q6_K GEMV and the Q4_0 expert slab (40 checks). |
| `Metal/Roofline.swift`, `swiftinfer roofline` | One large GEMV many times in one command buffer, against the streaming probe. |
| `Tests/.../QuantizedModelTests.swift` | A hand-built Q6_K block, and the Q4_0 file on both backends. |

## Try it

```sh
scripts/fetch-models.sh get olmoe-q4                     # 3.66 GiB, SHA-256 verified
.build/release/swiftinfer generate models/olmoe-1b-7b-0924-instruct-q4_0.gguf \
  --prompt "The capital of France is" --max-tokens 8 --backend metal
.build/release/swiftinfer bench models/olmoe-1b-7b-0924-instruct-q4_0.gguf --tokens 64
.build/release/swiftinfer roofline --format q8_0 --rows 49152 --columns 576
```

The Q4_0 file writes the same text as the Q8_0 one for the same prompt, and the CPU and GPU select the same 16 tokens. On this machine (release, M2 Max, not idle):

| File | Decode | Per token | Bandwidth | Ceiling | Share |
| --- | --- | --- | --- | --- | --- |
| OLMoE Q8_0 | **117.5 tok/s** | 8.51 ms (GPU 8.04) | 158 GB/s | 292 | 40% |
| OLMoE Q4_0 | **119.9 tok/s** | 8.34 ms (GPU 8.04) | 90 GB/s | 527 | 23% |
| SmolLM2 Q8_0 | **330 tok/s** | 3.03 ms (GPU 2.67) | 55 GB/s | 2,557 | 13% |

The v1 hypotheses (≥300 for SmolLM2, ≥100 for OLMoE) are met. Q4_0 is not faster than Q8_0 even though it reads half the bytes: the kernel is not bandwidth-bound, which is what the roofline says below.

## The Q6_K head

Q6_K is 256 weights in 210 bytes: 128 bytes of low nibbles, 64 bytes holding the high two bits, 16 int8 scales and one fp16 `d`. Four quant bytes and four scale indices work together:

```text
for each 128-weight half:
  q1 = (ql[l] & 0xF) | ((qh[l] >> 0 & 3) << 4) - 32      → weight l
  q2 = (ql[l+32] & 0xF) | ((qh[l] >> 2 & 3) << 4) - 32   → weight l+32
  q3 = (ql[l] >> 4)   | ((qh[l] >> 4 & 3) << 4) - 32     → weight l+64
  q4 = (ql[l+32] >> 4)| ((qh[l] >> 6 & 3) << 4) - 32     → weight l+96
  scales: is+0, is+2, is+4, is+6 where is = l/16
```

A hand-built block pins it: with `d = 1`, `scales = 1` and zero quants, every weight is −32; setting one high-bit pair gives 16 at weight 0; setting `scales[1] = 3` gives −96 at weights 16 to 31 (their quarter) while weight 48 stays −32. The real file then checks the whole path.

## The roofline, prediction by prediction

The command encodes 20 to 30 identical GEMVs into one command buffer, so the GPU's own clock measures the product and not the encoder. The bytes are modeled from the shape; the probe is the same streaming read as `metal-info`.

| Step | Prediction before the measurement | Measured |
| --- | --- | --- |
| scalar baseline, Q8_0 | the current one-weight-per-lane kernel: a few dozen GB/s, well under the 360 GB/s probe | **82 GB/s (22%)** |
| scalar baseline, Q4_0 | half the bytes, so about the same time as Q8_0, about 43 GB/s | **43 GB/s (12%)** |
| vectorized loads, 4 bytes/lane, Q8_0 | four quants per lane and four blocks per simdgroup should about double it | **121 to 136 GB/s (34–37%)** |
| vectorized loads, 8 bytes/lane, Q8_0 | more bytes in flight should add another 10 to 20% | **127 GB/s (35%)**, not kept |
| vectorized loads, 2 bytes/lane, Q4_0 | the Q4_0 analogue: about 60 GB/s | **56 GB/s (16%)** |
| the model, SmolLM2 and OLMoE Q8_0 | the GEMV is most of the step, so 1.4 to 1.5× | **269 → 330**, **83.8 → 117.5** (+23%, +40%) |

**The 70% target was missed.** The roofline says the kernel is instruction- and request-bound rather than short of bandwidth: the probe reaches 368 GB/s while the best GEMV reaches 35% of it, and doubling the bytes per lane did not help. The third planned step, several rows per simdgroup, was not built; it is the obvious next experiment, and the M9 record says so instead of claiming the target.

What the vectorization did buy is the model: **330 tokens/s** for SmolLM2 (was 269 to 290), **117.5** for OLMoE Q8_0 (was 83.8) and **119.9** for Q4_0 (was 82.4). The v1 hypotheses are met on this machine.

## How the tests prove it

- **`QuantizedModelTests`**: the hand-built Q6_K block, and the Q4_0 file on both backends with 16 identical tokens and the expected tensor formats (`token_embd` Q4_0, `output.weight` Q6_K, the experts Q4_0).
- **Kernel parity**: 40 checks, now including `embed_row_q4_0`, `gemv_q4_0`, `gemv_q6_K` and a Q4_0 expert slab; the worst error stays in the same range as M5's.
- **Validation**: the new GEMV and embedding kernels are siblings of the Q8_0 kernels with the same bounds guard, so the gate still has 14 twins and reports 17 violations, none from a real kernel.
- **Format tests**: every tensor of the Q4_0 file now has a CPU decoder; the "undecodable" warning is tested with Q4_K, which is still refused.
- **Roofline**: the command is a measurement, not an assertion; the numbers are recorded here, and the guide's table is the record.

The full suite is **467 tests in 48 suites**, green on both toolchains.

## What went wrong on the way

- **The 8-byte load was slower** than the 4-byte one (127 against 136 GB/s), so the prediction was wrong and the wider variant was removed.
- **Q6_K's scale indexing** is `is+0, is+2, is+4, is+6`, not `is, is+1, is+2, is+3`; the first hand-built block asserted the wrong positions and was corrected against the layout.
- **The Q4_0 refusal tests became obsolete**: Q4_0 is supported now, so one test became a two-backend equality test and the refusal test moved to a Q6_K **embedding**, which has no kernel. A Q6_K embedding is refused when the model is built, before any text.
- **`half` is a reserved type name** in Metal; the Q6_K loop's variable is `chunk`.
- **The Q4_0 expert kernel** needed the same byte-pointer slab arithmetic as the Q8_0 one (a float pointer plus a byte count is the wrong address).

## Not built (optional parts of M9)

The F16 KV cache, fused RMSNorm+GEMV, batched GEMM prefill, `MTLBinaryArchive`, Q4_K/Q5_K, `qwen2`/`qwen3moe` and the `xctrace` cross-check are not in this milestone. Each is recorded in the plan's M9 deviations rather than left implied.

## Read the code in this order

1. `Shaders/Quantized.metal`: the Q4_0 and Q6_K products and the expert variant.
2. `Formats/RowDecoding.swift`, the `.q6_K` cases: the CPU oracle.
3. `Metal/Roofline.swift`: what was measured and what was modeled.
4. `Tests/SwiftInferTests/QuantizedModelTests.swift`: the hand-built block and the real file.
