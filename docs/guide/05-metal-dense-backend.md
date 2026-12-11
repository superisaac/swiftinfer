# 05 · The dense model on the GPU

Milestone M5 runs the model of M4 on the GPU: the same 30 layers, the same weights in the same file, 483 kernel launches per token in one command buffer. The question is the one M4 asked of the CPU model, one level down: how can anyone know the kernels are right? A kernel that indexes one element wrong gives text that is fluent and wrong, and "the logits differ" does not say which of 483 launches did it. So the GPU model is held to the CPU model, which is the oracle, in three ways: every kernel on random data against its CPU function, every named intermediate of a real model against the CPU's, in the order the model computes them (the first one out of tolerance names the first wrong kernel), and the tokens themselves. Then there is a question the CPU never had to answer. A kernel can read or write past the end of a buffer and nothing in the output shows it, so the tests also run under Metal's validation layer, and a run fails when a *real* kernel is reported, after showing that the same gate does fail for kernels that were built to be wrong.

**Course lessons:** P004 (the matrix-vector product), P009 (stable softmax), P010 (RMSNorm), P015 (RoPE), P023 (cached single-token attention), P041 (buffer reuse and memory planning), P042 (checkpoint parity and the first divergence), P044 and P047 (the honest report).

> The counts in this chapter are M5's record. M7 and M8 added six kernels (two MoE routing/combine kernels and four expert GEMVs), so the library now has **28 kernels**, `check` runs **40 kernel checks**, the validation gate requires **14 twins** and reports **17** violations, and the shader lint is 723 lines. The M5 numbers are kept because they are what M5 measured; the plan's M8 result lists the new ones.

## What exists after M5

| Path | What it is |
| --- | --- |
| `Sources/SwiftInfer/Shaders/*.metal` | The kernels as plain text, compiled at start-up (D3): `Common` (the Q8_0 constants and the two threadgroup reductions), `Embed`, `Norm`, `Gemv`, `Rope`, `Elementwise` and `Attention`. 15 model kernels, and the 3 probe kernels of M0 in `Probe`. |
| `Metal/WeightStore.swift` | The model file as one `MTLBuffer` without a copy, and `WeightBinding`: a buffer, a byte offset, a format and a shape. |
| `Metal/ScratchPlan.swift` | Every activation buffer, sized once from the shape of the model (P041). Nothing is allocated while a token is generated. |
| `Metal/StepEncoder.swift` | The Swift side of every kernel launch, and the one command buffer a step goes into. Capture mode lives here. |
| `KV/MetalKVCache.swift` | The KV cache in GPU memory, behind the same `KVLayout` as the CPU cache. |
| `Metal/MetalModel.swift` | `MetalModel`, a `DecoderBackend`: the session, the sampler and the commands do not know which backend they drive. |
| `Model/Captures.swift` | The named intermediates of a step, the tolerance, and the first-divergence report (P042). The CPU model hands out the same names. |
| `Metal/KernelParity.swift`, `ModelParity.swift`, `CheckReport.swift` | What `swiftinfer check` runs: the kernels on random data, and a real model capture by capture. |
| `Model/TrafficModel.swift`, `Session/BenchReport.swift` | The bytes a token reads, worked out from the tensor sizes, and `swiftinfer bench`. |
| `Session/GenerateReport.swift` | `generate --backend metal`: the same loop, other rows in the report. |
| `scripts/test.sh --validate`, `scripts/check-validation-log.sh` | The Metal tests under Metal's API and shader validation, and the scan of their log that decides whether a kernel went out of bounds. |
| `scripts/check-shaders.sh` | The offline lint: the shader text compiled with every warning an error (needs the Metal Toolchain; skipped with a message without it). |
| `Tests/SwiftInferTests/Metal*Tests.swift`, `CaptureTests.swift`, `Support/GPUSupport.swift`, `Support/TwinKernels.swift` | See "How the tests prove it". |

## Try it

```sh
swift build -c release
.build/release/swiftinfer check                                                        # 29 kernel checks, no model file needed
.build/release/swiftinfer check models/SmolLM2-135M-Instruct-Q8_0.gguf --tokens 8      # and 8 positions of the real model, capture by capture
.build/release/swiftinfer generate models/SmolLM2-135M-Instruct-Q8_0.gguf --prompt "Once upon a time" --max-tokens 64 --backend metal
.build/release/swiftinfer bench models/SmolLM2-135M-Instruct-Q8_0.gguf
scripts/test.sh --validate     # the Metal tests under validation, then the gate
scripts/check-shaders.sh       # the offline lint
```

The text of the third command is, byte for byte, the text of the same command with `--backend cpu` (228 bytes; the test of the chapter compares them). The report differs in the rows that describe the backend:

```
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
backend       metal: Apple M2 Max, one command buffer per token
shaders       compiled at start-up: library 1 ms, pipelines 1 ms
weights       138.1 MiB: the mapped file itself, bound to the GPU without a copy (0.0 ms)
load          63 ms (the weights stay memory-mapped: pages are read as they are first used)
KV cache      68 positions, 3.0 MiB (45.0 KiB per position)
prompt        4 tokens
prefill       4 tokens in 0.04 s (110.2 tokens/s)
decode        63 steps in 0.22 s (288.4 tokens/s)
finish        length after 64 generated tokens
sampling      greedy
```

The CPU run of the same prompt decodes at 30.3 tokens per second. `bench` runs the prompt and 128 greedy tokens twice and labels every figure as measured or modeled:

```
model         SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)
backend       metal: Apple M2 Max, one command buffer per token
shaders       library 1 ms, pipelines 1 ms (compiled at start-up)
build         release
load          70 ms
KV cache      132 positions, 5.8 MiB
prompt        4 tokens, then 128 greedy tokens in each of two runs

first run     [measured] prefill 4 tokens in 41.40 ms (96.6 tokens/s): includes reading the weights from disk and warming the GPU
second run    [measured] prefill 4 tokens in 11.90 ms (336.1 tokens/s): prefill is the decode loop (plan D6), so it should match decode
decode        [measured] 128 steps in 0.511 s = 250.6 tokens/s; per token mean 3.99 ms, median 4.01 ms, fastest 2.86 ms, slowest 5.92 ms
per token     [measured] GPU busy 3.45 ms (the GPU's own clock); encoding on the CPU 0.13 ms; commit to completion 3.85 ms, of which 0.40 ms is not GPU work

weights       [modeled from the tensor sizes in the file] 143.0 MB read per token
KV traffic    [modeled] 45.0 KiB per cached position; 3.2 MB at the mean context of 69 positions
bandwidth     [modeled bytes / measured GPU time] 42 GB/s achieved
probe         [measured] streaming read: best 372 GB/s, mean 363 GB/s (the same probe as metal-info)
ceiling       [modeled] 2546 tokens/s: the modeled bytes at the probe's best bandwidth; measured decode is 10% of it

parity        PASS: the first 4 prompt tokens against the CPU model: all 1092 captures of 4 positions are within tolerance; the closest is result_output at position 0, 0.056 of the allowance (largest absolute error 4.86e-05)
```

The last row is plan layer 9: a `bench` that cannot say whether the GPU still agrees with the CPU would report a fast wrong model as a fast model. Both reports are from a release build; a debug build prints a `build` row that says so, because the library is optimized in both (D17) but the numbers to quote are the release ones.

## One token on the GPU

```
token ─► embed_row ─► ┌ for each of the 30 layers: 16 dispatches ─────────────────────────────────┐
                      │  rmsnorm                         gemv Wq, gemv Wk, gemv Wv                │
                      │  rope on q, rope on k            kv_append, attention_decode              │
                      │  gemv Wo, add_residual           rmsnorm                                  │
                      │  gemv Wgate, gemv Wup, swiglu    gemv Wdown, add_residual                 │
                      └────────────────────────────────────────────────────────────────────────────┘
                      ─► rmsnorm ─► gemv (the tied head) ─► 49,152 logits
```

That is `MetalModel.encode`, one function that reads like `CPUModel.step`. A step is **1 + 16 × 30 + 2 = 483 dispatches in one command buffer and one compute encoder** (plan D4). The encoder is serial, so each dispatch sees the writes of the one before it, and nothing returns to the CPU until the logits are done. The plan's section 10 had guessed about 425 dispatches; 483 is counted, not estimated: a counter in the encoder, a test on tiny models of one to four blocks in three formats, and a test on SmolLM2 itself. A second counter, on the context, counts the command buffers that were committed, and the tests require exactly one per token, at the start of a run and deep into it, and none for a token that is refused.

Everything before the encoder starts is checked before the GPU is touched, as on the CPU: the token is in the vocabulary, the position is the next free one, and the cache has room. The CPU computes the RoPE cosines and sines of the token's position in Double, rounds them once to Float and writes them into two small buffers that every layer shares. The kernel is then two lines of arithmetic, and a long context does not lose accuracy to a Float angle. After the command buffer completes without an error, the cache's length moves up by one; if it fails, the position the kernels wrote is unreachable, so a failed step leaves no trace, which is the GPU's version of M4's repair of a step that fails half way.

### The weights are the file

`MappedFile` already maps the file for the CPU. On Apple silicon the GPU reads the same memory, so one `MTLBuffer` wrapped around those pages (`makeBuffer(bytesNoCopy:)`) lets a kernel read every quantized block exactly as the file stores it: 138.1 MiB, bound in 0.0 ms, no weight converted and none copied (D2). The length has to be a multiple of the 16 KiB page, so the file size is rounded up and the tail reads as zeros; no tensor lies in it. The buffer is created untracked: it is never written, so Metal has no hazards to track between dispatches that read it. A tensor is a buffer, a byte offset, a format and a shape, and the kernel receives the buffer already offset to the tensor's first byte.

Byte offsets and row starts are **64-bit** inside every kernel (`ulong(row) * rowBytes`), because a tensor can lie above 4 GiB (plan risk R7). A 32-bit address would pass every test on a 138 MB model and read the wrong weights from a 7 GB one, so two tests use sparse files: a tensor that starts exactly 4 GiB after a decoy of the same shape, and a table of 2,100,000 rows of 2,048 Q8_0 weights (4.57 GB) whose row 2,050,000 is the only one that is not a hole. A kernel that kept 32 bits of the address would read zeros there. Both the embedding and the matrix-vector product have to find the row; planted bugs with a 32-bit row offset in each of them are caught by that test and by nothing else (see the planted bugs).

### The kernels

| Kernel | Grid | What it does |
| --- | --- | --- |
| `embed_row_{f32,f16,bf16,q8_0}` | one thread per feature | One row of `token_embd`, decoded to Float32. |
| `rmsnorm` | one threadgroup of 256 threads | Each thread sums the squares of a strided share, `simd_sum` inside a simdgroup, the partial sums added in threadgroup memory. `out` is not `x`. |
| `gemv_{f32,f16,bf16,q8_0}` | one simdgroup per output row, 4 rows (128 threads) per threadgroup | Lane `l` reads weight `l` of every 32-weight step; the lanes are added with `simd_sum`. The readable baseline that M9 tunes. |
| `rope_norm`, `rope_neox` | one thread per rotated pair, grid (pairs, heads) | In place; the angles come from the CPU. Adjacent features for `llama`, half a head apart for the models of M7. |
| `kv_append` | one thread per element | The rotated key and the value into the slot the layout names. |
| `attention_decode` | one threadgroup per query head, 128 threads | The scores of every visible position, a stable softmax, the weighted sum of the values. Query head `h` reads KV head `h / (Hq / Hkv)`. |
| `swiglu`, `add_residual` | one thread per element | `silu(gate) * up`, and `x += y` in place. |

The bf16 kernels are not in the plan's catalogue, which listed three formats. They cost a few lines each and the tiny test models cover bf16, so the format has a kernel and a test instead of an error. Q4_0 and the K-quants have no kernel yet (M9): a model that holds one is refused when it is loaded, with a message that names the tensor, not when the first token meets it.

**Float32 here, Double on the CPU.** The kernels accumulate in Float32 (D7) and the CPU oracle in Double (D16), so the two agree to rounding and not bit for bit (C11). Which of the two is wrong when they differ is exactly what the parity tests settle, so they are written to be more demanding than the model needs: see below.

### Attention keeps its scores in threadgroup memory

One threadgroup per query head scores the visible positions (each of 128 threads takes a strided share), subtracts the largest score, exponentiates, and then each thread produces a strided share of the output features as the weighted sum of the values divided by the sum. The scores take four bytes per visible position in threadgroup memory, so a context is limited by those 32 KiB: the host refuses more than 4,096 positions (16 KiB of them). A longer context is the online softmax of P019, which this milestone does not have. The host sizes that memory for each dispatch (`setThreadgroupMemoryLength`), and the kernel declares no array for it, because of what Metal's validation does to a static one (see below).

## How the kernels are checked

### One kernel, one CPU function

`swiftinfer check` runs every kernel through the same `StepEncoder` methods that the model uses, on random data, and compares it with the CPU function of the same name. Weights are random *bytes in the file's format*: a Q8_0 block is a random half-precision scale and 32 random signed bytes, so both sides decode the same bytes and no quantizer is involved. Shapes are SmolLM2's (576 wide, 9 query and 3 KV heads of 64, a 1,536-wide feed-forward, a vocabulary of 49,152) and ragged ones that no model has: a row count that is not a multiple of the four rows of a threadgroup, a vector shorter than a simdgroup, a context of 129 positions, buffers at an offset in their buffer.

A result passes when every element is within `4e-5 + 8e-5 · |expected|` of the CPU's value (the starting point of P035). The 29 checks of the standard suite, measured in a release build:

| Kernel | Largest error | Share of the allowance used (worst shape) |
| --- | --- | --- |
| `embed_row_*`, `kv_append`, `add_residual` (copies and one addition) | 0 | 0.000 |
| `rmsnorm` (1, 33, 576 and 4,096 features) | 4.77e-7 | 0.002 |
| `gemv_f32`, `gemv_f16`, `gemv_bf16` | 3.58e-7 | 0.005 to 0.006 |
| `gemv_q8_0` (up to 49,152 rows × 576 columns) | 4.77e-7 | **0.010** |
| `rope_norm`, `rope_neox` | 2.38e-7 | 0.002 |
| `attention_decode` (1, 17 and 300 of 512 positions) | 2.09e-7 | 0.003 |
| `swiglu` | 1.91e-6 | 0.002 |

The worst kernel uses 1.0% of the allowance, so the tests hold the kernels to a tenth of it (`4e-6 + 8e-6 · |expected|`) and every check still has a tenfold margin, and a kernel that is off by one part in ten thousand does not pass. A test shows that the checks are not vacuous: with no allowance at all, the copies still pass (they are exact) and the arithmetic kernels fail, because Float32 sums and Double sums differ in their last bits. Other tests use inputs whose answers are worked out by hand and share no code with anything: the scale `1/√dh` of attention, with two positions; a softmax whose scores are 800 and would overflow if the maximum were not subtracted; an RMSNorm whose epsilon is inside the root; the two RoPE pairings on one head of four features; a Q8_0 block with a different scale for each block and a different quant for each lane.

### A real model, capture by capture

Every kernel can be right and the model still wrong, because the model is also *which* kernel runs on *what* and in what order. So both models run the same tokens, and each hands its named intermediates to a closure in the order it computes them. The names are llama.cpp's callback names where it has one, with the layer after a dash: `inp_embd`; `attn_norm-L`; `Qcur-L` and `Kcur-L` (both after RoPE) and `Vcur-L`; `ffn_inp-L` (the stream after the attention); `ffn_norm-L`; `l_out-L`; `result_norm`; `result_output`; and two names of this engine's own, `attn_context-L` (the attention output, before the output projection) and `ffn_act-L` (`silu(gate) * up`, before the down projection). That is 3 + 9 per layer: 273 captures per token for SmolLM2. `Captures.swift` is the one place that spells them, so the two models and the tests cannot drift apart.

Capture mode is the slow diagnostic path, and it is a mode, not the default: after every capture the work so far is committed and waited for, the buffer is copied out, and a new command buffer starts. A test shows that the logits are the same bits with and without a capture closure, and that a captured step commits one command buffer per capture plus one, which is how the counter tells the slow path from the fast one.

The two lists are compared from the front. **The first capture that is out of tolerance names the first kernel whose output is wrong:** everything before it agreed, everything after it is infected, and the fault is in that kernel or in the one step between it and the capture before it. The report says so in one sentence, "first divergence at `Qcur-0` (capture 3 of 273): element 5 is … on the candidate and … on the reference, 41.2 times what the tolerance allows". The tolerance of a capture is `absolute + relative · |reference| + vectorRelative · (the largest |reference| of the vector)`. The last term is there because rounding errors scale with the largest numbers that went into a result, and not with the result's own size: a small element next to a large one is allowed the error of the large one.

The tolerance for a whole model is `1e-4 + 2e-4 · |ref| + 2e-5 · max|ref|`. It was set by measurement and not by what makes a test pass, and what was measured is:

- SmolLM2, 4 positions, the default prompt: **1,092 captures all within tolerance; the closest is `result_output` at position 0, at 0.056 of the allowance** (largest absolute error 4.86e-5).
- SmolLM2, 90 positions of a repeated sentence: **24,570 captures all within tolerance; the closest is `l_out-10` at position 0, at 0.088 of the allowance** (largest absolute error 9.82e-5). The run takes 7.7 seconds, nearly all of it the capture mode.
- On the 13 tiny models of the tests the closest is at 0.004 to 0.009.

A test asserts that the closest capture stays below 0.05 on every tiny model, and below 0.5 on the real one, so that the tolerance cannot drift up unnoticed to the point where it hides a fault. Tests also show that the comparison can fail: a wrong tensor (one of 12 tensor and capture pairs, such as the key matrix of layer 1 or the attention norm of layer 0) is reported at the first capture that tensor can change, with a ratio of at least 10, and nothing before it is blamed.

### The tokens

For each of M4's four golden prompts, 64 greedy tokens from the Metal model are the CPU model's tokens, with the finish reason and the text equal, and exactly one command buffer was committed per token fed (prompt tokens plus decode steps) and 483 kernels dispatched per token. Six seeds of tiny models do the same for 40 steps each. This is the exit criterion "greedy tokens equal the CPU's for 64 steps", and it is the weakest of the three evidence: a model can be slightly wrong and still pick the same token. The captures are what make it more than that.

## Validation: can an out-of-bounds access be seen?

A kernel that stores one element past the end of a buffer usually lands in the slack of its page, so it breaks nothing and every test passes. Metal's validation layers see it: `MTL_DEBUG_LAYER=1` (the API layer) and `MTL_SHADER_VALIDATION=1` (the shader layer, which instruments the kernels), and `OS_ACTIVITY_DT_MODE=YES` so that the report is printed in the clear and not redacted to `<private>`. A violation prints `[GPUDebug] Invalid device store at offset N, executing kernel function: "NAME"` followed by the buffer, the dispatch and a frame. **And the command buffer still completes, with no error, and `swift test` still exits 0.** So the only gate is a scan of the output, and a gate that scans for a message is worth something only if it is shown to fire.

`scripts/test.sh --validate` runs the Metal tests under validation and hands the log to `scripts/check-validation-log.sh`, which fails unless:

1. both banners ("Metal API Validation Enabled", "Metal GPU Validation Enabled") are in the log, so validation was really on, and no report is redacted;
2. every `[GPUDebug]` line names a kernel whose function starts with `twin_` (a report about a real kernel, or one that names no kernel, is a failure), and nothing aborted the run;
3. every twin that announced itself (`twin kernel: twin_x`, written to standard error just before it goes out of bounds) has a report that names it, and at least as many twins announced themselves as there are kernel families (11).

The script has a self-test of nine made-up logs, each broken in one way, and the wrapper runs it first. The twins are the proof that the gate fires: **a twin is a copy of a real kernel, taken from the bundled shader text under the name `twin_<kernel>`, with its bounds guard cut out** (the first statement, `if (i >= count) return;`), or, for a kernel that has no guard (`rmsnorm` and `attention_decode` trust their `count` and `visible`), launched with a forged size. There are eleven, one per kernel family: `embed_row_f32`, `embed_row_q8_0`, `rmsnorm`, `gemv_f32`, `gemv_q8_0`, `rope_norm`, `rope_neox`, `kv_append`, `attention_decode`, `swiglu` and `add_residual`. The f16 and bf16 kernels are the f32 kernel with another element type, and a test requires their guards to be textually equal to their f32 sibling's. Each twin runs twice: in bounds, where it must give the real kernel's result bit for bit, and the real kernel's must be what the CPU works out; and past its bounds, where it must complete, where (outside validation) its stores can be seen in the slack after the buffer, and where validation must report it by name. A test checks that the twin is the real kernel's text with two edits, the name and the guard, by undoing the edits and comparing.

The result on this machine, from `scripts/test.sh --validate` (83 tests of the Metal suites, about 16 seconds of test time):

```
validation gate: ok. 13 report(s), all of them from the 11 twin kernels; none from a real kernel
```

Thirteen reports: nine of the twins are reported once, and `gemv_f32` and `gemv_q8_0` twice each, at two different offsets (both are loads past the end of the weights; why validation reports those two kernels twice was not investigated). Of the 13, two are stores (the two embedding twins) and eleven are loads. There is no report from any real kernel, including `attention_decode` at 4,096 positions and the 4.57 GB tables.

### Two traps in the twins

- **A twin that did not seem to go out of bounds.** The first `add_residual` twin ran 64 threads past the end and left the slack untouched. It computes `x[i] += y[i]` where `i` is past the end, and the slack held zeros: it added zero and wrote the same bits back. The `kv_append` twin did the same with the sentinel it had read from the key and stored into the cache. The fix is a different sentinel byte for every slack: the slack a launch may only read holds 0x3C, and the slack that a store would change holds 0xA5, so a store of something read is a store of something else.
- **Metal packs small buffers together.** A probe on this machine put 64-byte buffers 256 bytes apart (`allocatedSize` equal to the length), so an overshoot from a small buffer lands in a *neighbor*, which in a test process is another test's buffer. Buffers larger than 16 KiB (a probe: lengths of 16,385 bytes and up) have their own pages, and a 20,000-byte buffer has `allocatedSize` 32,768. So every buffer a twin goes past is larger than 16 KiB, and a launch checks the slack before it goes ahead and refuses (a typed error) when the allocator no longer behaves like that.

### Validation doubles static threadgroup memory

The first run of the kernel tests under validation aborted the process with a failed assertion in the debug layer: the real `attention_decode` was over the 32 KiB limit. It declared `threadgroup float scores[4096]` and a scratch of 32 floats, 16,512 bytes, which is legal. Two probes, outside the repository, found what validation does to it: **shader validation doubles the static threadgroup memory of a kernel it instruments.** An array of 2,048 floats (8,192 bytes) reports 16,384, and one of 4,096 floats reports 32,768, so the kernel's 16,512 became 33,024 against a limit of 32,768, and every dispatch of it aborted the process, whatever `visible` was. Memory that the host sizes (`setThreadgroupMemoryLength`, an argument `threadgroup float *scores [[threadgroup(0)]]` in the kernel) is not doubled: the probe ran fine with 24,000 bytes under validation. So the scores moved to host-sized memory, the host rounds the size up to a multiple of 16 as Metal requires, and `StepEncoder.maximumContext` stays 4,096 as a policy that the host enforces (by arithmetic the kernel's memory would hold 8,160 positions, but nothing has run beyond 4,096). A test accepts a cache of 4,096 positions and refuses one of 4,097 with the reason.

## Throughput

The numbers above are from a release build on an Apple M2 Max (SmolLM2 Q8_0, greedy, a 4-token prompt and 128 tokens, the second of two runs, so the weights are in memory and the GPU is warm). Two runs of `bench` in a row:

| | Run 1 | Run 2 |
| --- | --- | --- |
| Decode | 250.6 tokens/s | 260.2 tokens/s |
| Mean per token | 3.99 ms | 3.84 ms |
| GPU busy (the GPU's own clock) | 3.45 ms | 3.43 ms |
| Encoding on the CPU | 0.13 ms | 0.13 ms |
| Commit to completion | 3.85 ms | 3.70 ms |
| Bytes read per token (modeled) | 146.2 MB | 146.2 MB |
| Bandwidth achieved (modeled bytes over measured GPU time) | 42 GB/s | 43 GB/s |
| Streaming-read probe, best | 372 GB/s | 369 GB/s |
| Ceiling (modeled bytes at the probe's bandwidth) | 2,546 tokens/s | 2,524 tokens/s |

The CPU model decodes the same prompt at 30.3 tokens per second, so the GPU is about 8 to 9 times faster. **And it is about 10% of what the memory allows. The plan's hypothesis, at least 300 tokens per second, is falsified.** A token reads 143.0 MB of weights (143,026,020 bytes, worked out from the header by hand in a test and then by the traffic model) plus 45 KiB of cache per position, and the probe streams at about 370 GB/s, so the ceiling is 2,500 tokens per second. The kernels reach 42 GB/s.

Where does the time go? Dispatch overhead cannot be the main cause: 483 dispatches at the 1.2 microseconds that `metal-info` measures for a dependent dispatch that does nothing would take about 0.6 ms of the 3.45 ms of GPU time (7.1 microseconds per dispatch on average), and the CPU encodes all of them in 0.13 ms. The rest is the kernels, which are the readable baseline: in `gemv_q8_0` a simdgroup computes one row, and each lane reads one quantized byte of every 34-byte block. The gap is what was measured, and not its cause: nothing has been profiled. A likely cause, and it is a hypothesis, is that reads this narrow do not keep enough memory requests in flight; M9 owns the experiment (vector loads, several rows per simdgroup, a profile with `xctrace`). Until then the honest report is the one `bench` prints: the modeled ceiling beside the measured rate, and the share.

The cost of starting up was a risk of its own (R6): the 18-kernel library compiles in 61 ms in `metal-info` and its pipelines in 2 ms; after an edit to a shader (a source the system has not seen) the library takes 20 ms and the pipelines 0 ms; a later launch with the same source reports 1 ms for the library, because Metal caches libraries by their text. M0 measured the very first compile of a cold process at about 440 ms.

## How the tests prove it

M5 adds 82 test functions in 7 suites on top of M4's 357. They need no model file except where noted, and run in about a second each:

- **`MetalKernelTests`** (26): the standard suite of `check` with a tenth of the allowance, and that it covers every kernel of the library; the zero-allowance test above; every format and buffer offset of the embedding; every row count around four and column counts around 32 for the matrix-vector product, in every format; both RoPE pairings and partial rotary; the slots `kv_append` writes; attention with grouped heads, head sizes of 8 to 256 and contexts up to 4,096; and the hand-computed cases above.
- **`MetalWeightStoreTests`** (6): the buffer is the file's own pages; every tensor binds with its own offset, format and shape; the two sparse-file tests of R7.
- **`CaptureTests`** (7): the names, the order, the allowance (exactly the allowance passes), NaN, infinity and a zero allowance, the first divergence and the errors for lists that cannot be compared. The CPU model's captures are checked too: every name once, in order, with the lengths the model has, and a closure changes no logit.
- **`MetalModelTests`** (16): the capture comparison on 13 tiny models and the logits against the Double reference; 6 seeds of greedy runs; capture mode changes nothing; one command buffer per token, and none for a refused token; the dispatch count for three formats; rollback; the cache contents against the CPU cache; the budget; every refusal equal to the CPU's, word for word; a format with no kernel refused by name; the context limits; and the first-divergence tests.
- **`MetalSessionTests`** (13): `generate` text equal on both backends, the report names the backend that ran, a quantized model refused; `bench` labels and its failures; `check` and its failures; the scratch plan against hand-computed float counts; the traffic model on tiny models by hand.
- **`MetalRealModelTests`** (7, SmolLM2 only): the 273 captures at 36 positions, the 64 golden tokens, 483 dispatches, the command-line text, the traffic model and `bench` with a passing parity row.
- **`MetalValidationTwinTests`** (7): the twin tests of the previous section.

A test that can only pass is no test, so several of them exist to fail on purpose: the zero-allowance checks, a `bench` with a zero tolerance that must say FAIL and name the first divergence, a `check` with a zero kernel tolerance that must fail and say which kernels, and the wrong-tensor tests. Two assertions that could not fail were found by reading the tests: an `|| true` in the capture tests and another in the session tests. Both were replaced by assertions that can.

### Bugs planted on purpose

The M5 tests passed the first time they ran, so two bugs were planted in the library one at a time, and the library was restored byte for byte after each run: a 32-bit row offset in `embed_row_q8_0` and another in `gemv_q8_0`. Both were caught, and **only** by the sparse-table test of risk R7 (a row at byte 4.57 GB), not by any test on SmolLM2 or on random weights, which is why that test exists. A third deliberate fault, a wrong tensor handed to the capture comparison, is exercised by the first-divergence tests: 12 tensor and capture pairs each fail at the first capture the tensor can change, with a ratio of at least 10, and nothing before them is blamed.

## What went wrong on the way

- **The dispatch count was wrong three times.** The plan guessed about 425; a working note said 17 per layer and 513; the code does 16 per layer and 483. The number is now counted by a counter and asserted on tiny models and on SmolLM2, and the comments say how it adds up.
- **Validation aborted the process** because it doubles static threadgroup memory. See above.
- **The gate could not see its own twins** until the sentinels were different, and until the buffers were larger than 16 KiB. See above.
- **The first throughput hypothesis was wrong by a factor of about 10** relative to the ceiling, and by 17% relative to the plan's 300 tokens per second. The ceiling was right, and the kernel was the baseline it was meant to be.

## Deliberate differences from llama.cpp

| llama.cpp | Here | Why |
| --- | --- | --- |
| Metal kernels with simdgroup matrices, several rows per simdgroup, tuned for the Apple GPU. | One simdgroup per row, one weight per lane. | Readable first, measured next (M9). |
| Flash attention with an online softmax and no context limit. | Scores in threadgroup memory, 4,096 positions. | P019's online softmax is a milestone's worth of work; the limit is stated and tested. |
| Fast math. | `mathMode = .safe` | Parity work first. Fast math is a measured experiment. |

## Not covered yet

- Q4_0, Q6_K and the other K-quants have no kernel (M9). A model that holds one is refused at load.
- Contexts above 4,096 positions (online softmax, P019).
- MoE on the GPU (M8). M7 builds it on the CPU first.
- Speed. About 250 to 290 tokens per second, a tenth of the modeled ceiling. Nothing has been tuned.

## Read the code in this order

1. `MetalModel.swift`: `encode` is the whole token, and reads like `CPUModel.step`.
2. `StepEncoder.swift`: one method per kernel, each checking its arguments before it encodes.
3. `Shaders/Gemv.metal`, then `Attention.metal`: the baseline product, then the one kernel with a threadgroup reduction and a convention in it (GQA).
4. `WeightStore.swift` and `ScratchPlan.swift`: the file as a buffer, and the buffers that never change.
5. `Captures.swift` and `ModelParity.swift`: the first-divergence report.
6. `KernelParity.swift` and `Tests/SwiftInferTests/MetalKernelTests.swift`: what "equals its CPU function" means.
7. `Tests/SwiftInferTests/Support/TwinKernels.swift` and `scripts/check-validation-log.sh`: how a gate is shown to be able to fail.
