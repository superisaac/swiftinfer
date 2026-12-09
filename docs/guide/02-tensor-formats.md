# 02 · Tensor formats and CPU dequantization

Milestone M2 turns the bytes of one row of a weight matrix into numbers. It does this for the five formats the two target models use (F32, F16, BF16, Q8_0, Q4_0), in the two ways a kernel can use a row: decode it into Float32 and then multiply, or multiply while decoding. It also builds the ruler that every later milestone measures with: four numbers that say how far apart two vectors are.

**Course lessons:** P029 (symmetric INT8), P030 (groupwise scales), P031 (pack and unpack int4), P032 (dequantize, then GEMV), P033 (fused GEMV), P034 (quantization error propagation).

## What exists after M2

| Path | What it is |
| --- | --- |
| `Sources/SwiftInfer/Formats/RowDecoding.swift` | `GGMLType.dequantize(row:columns:into:)` and `GGMLType.dot(row:columns:with:)` for F32, F16, BF16, Q8_0 and Q4_0, plus `FormatError`. |
| `Sources/SwiftInfer/Formats/ErrorMetrics.swift` | Cosine, maximum absolute error, RMSE and argmax agreement, summed in Double. |
| `Sources/SwiftInfer/GGUF/GGUFFile+Rows.swift` | One row of one tensor straight from the mapped file: `withRow`, `dequantizeRow`, `dot(row:of:with:)`. |
| `Tests/SwiftInferTests/Support/QuantReference.swift` | Encoders that transliterate llama.cpp's quantizers, and a second set of decoders written in Double. They share no code with the library. |
| `swiftinfer inspect` | New warning: tensors whose format this build cannot decode yet (for the OLMoE Q4_0 file: the Q6_K `output.weight`). |

## Try it

```sh
scripts/test.sh --filter Format --filter ErrorMetrics        # about 1.5 s with the SmolLM2 file present
SWIFTINFER_EXHAUSTIVE=1 scripts/test.sh --filter FormatReal  # every Q8_0 block of the SmolLM2 file: about 75 s, debug build
swift build -c release && .build/release/swiftinfer inspect models/headers/olmoe-1b-7b-0924-instruct-q4_0.gguf | tail -5
```

## Five formats

A row of `columns` weights is stored as a whole number of blocks. A block is the unit that shares one scale (P030's "groupwise scale", with a group of 32).

| Format | Weights per block | Bytes per block | Layout of a block | Weight `w[j]` |
| --- | --- | --- | --- | --- |
| F32 | 1 | 4 | little-endian IEEE single | the number |
| F16 | 1 | 2 | little-endian IEEE half | the number, widened (exact) |
| BF16 | 1 | 2 | the top 16 bits of an F32 | the 16 bits followed by 16 zero bits |
| **Q8_0** | 32 | 34 | fp16 `d`, then 32 signed bytes `q` | `q[j] · d` |
| **Q4_0** | 32 | 18 | fp16 `d`, then 16 bytes of two nibbles | `((byte[j] & 0xF) − 8) · d` for `j < 16`; `((byte[j − 16] >> 4) − 8) · d` for `j ≥ 16` |

The scale `d` comes first in both quantized formats, and it is a half-precision float, not a Float32.

### Q8_0

The fixture `FormatFixtureTests.q8Block` is one block, derived by hand:

```
00 38 | 00 01 FF 7F 80 10 F0 02 | 00 00 ... 00        scale 0x3800 = 0.5, then 32 signed bytes
decodes to  0, 0.5, -0.5, 63.5, -64, 8, -8, 1, 0, 0, ...
```

A signed byte times an fp16 scale needs at most 8 + 11 bits, so the Float32 product is exact (for Q4_0 it is 4 + 11 bits). The decoded weight is therefore exactly `q · d`: the only error in a quantized row is the one the quantizer made when it chose `q` and `d`.

### Q4_0, and why the course's format does not carry over

This is plan C4, the convention most likely to be silently wrong. The course (P031) packs two's-complement nibbles as adjacent pairs, with a separate Float32 scale array. GGUF's Q4_0 differs in three ways:

```
GGUF Q4_0, one block of 32 weights          the course's Q4
  byte:  0   1   2  ...  15                   byte:  0     1     2   ...
  low :  w0  w1  w2 ...  w15                  low :  w0    w2    w4  ...
  high:  w16 w17 w18 ... w31                  high:  w1    w3    w5  ...
```

1. **Nibble order.** Low nibbles are weights 0 to 15 and high nibbles are weights 16 to 31. A byte does not hold two neighbours.
2. **Offset binary.** A nibble `n` stands for `n − 8`, so 0 to 15 mean −8 to 7, and 8 means zero. It is not two's complement.
3. **The scale can be negative.** llama.cpp's quantizer finds the element with the largest magnitude, keeps its sign, and maps it to code 0 (that is −8): `d = max / −8`. If that element is positive, `d` is negative.

The fixture `FormatFixtureTests.q4Block` has scale 1 and byte `j` equal to `((15 − j) << 4) | j`. The real layout reads weights −8, −7, −6, … for the first bytes; the adjacent-pair reading of the same bytes gives −8, 7, −7, 6. The test also decodes the fixture with the course's layout (`QuantReference.decodeQ4_0AsAdjacentPairs`) and requires the two readings to differ in 30 of the 32 weights. A fixture that cannot tell the layouts apart would prove nothing, so this is checked rather than assumed.

## Two ways to use a row

`dequantize(row:columns:into:)` writes the whole row as Float32 (P032). It is simple, and easy to check against a fixture.

`dot(row:columns:with:)` multiplies a row with a vector while it decodes (P033). For a quantized block it adds up `q[j] · x[j]` first and multiplies by the block's scale once at the end, which is what a Metal kernel will do. Nothing is stored.

Both sum in **Double** and return a Float. The CPU path is the oracle that the Metal kernels are measured against (plan layer 4), so it should be more accurate than they are, not equal to them. The two ways must agree, and `fusedMatchesStaged` checks that for all five formats on seeded random rows.

Activations stay Float32. llama.cpp instead rounds them to Q8_0 before a Q4_0 or Q8_0 dot product (plan C11), so agreement with llama.cpp can only be by tolerance, never bit for bit.

A row is exactly `rowByteCount(columns:)` bytes, and `validate` checks that before any index is computed. After that check every read is inside the row, which is why the decoders can be plain loops. The checks are typed errors (`FormatError`): an undecodable type, a row of the wrong size, a column count that is not a positive multiple of the block size, and a vector or output of the wrong length.

## How wrong is a decoded row?

### Q8_0: not quite half a step

The plan's first exit criterion said the Q8_0 round-trip error is bounded by half a quantization step. That is not true as stated, and the reason is worth knowing. llama.cpp's quantizer computes `d = max|x| / 127` and `q = round(x / d)`, but stores `d` rounded to fp16, call it `d16`, and the decoder multiplies by `d16`:

```
x − q·d16 = d·(x/d − q) + q·(d − d16)
|error|  ≤ d/2 + 127·|d − d16|
```

The first term is the rounding of `x/d` to an integer. The second term is the cost of storing the scale in 16 bits, and it grows with the code: an element near the block maximum has `q` near 127. With a normal fp16 scale `|d − d16| ≤ d · 2^−11`, so the bound is about `0.562 d`. For scales below the fp16 normal range the spacing is the absolute 2^−24, which is why the bound is written with `|d − d16|` instead of a relative figure.

`q8ScaleRoundingPastHalfStep` builds a block that exceeds half a step. The scale `d = 1.0003` lies between the fp16 numbers 1.0 and 1.00098 and is stored as 1.0. The element `126.49 · d = 126.528` has code 126 and decodes to `126 · 1.0 = 126`. Its error is 0.528, against half a step of 0.500, and inside the bound of 0.538. The round-trip test (`q8RoundTrip`) checks every element of 8,192 heavy-tailed weights at four weight scales (0.001 to 30) against the bound, and also requires the largest error to reach 0.45 steps, so the test cannot pass on data the quantizer barely touches.

### Q4_0: the extreme that is clamped

With 16 codes for −8 to 7, the block's largest element takes code 0 and is almost exact. An element as large but of the opposite sign would need code 16, which does not exist, so it is clamped to 15: it loses a full step. The bound is therefore `|d|/2 + 8·|d − d16|` for every element, and `|d| + 8·|d − d16|` for an element in the clamped zone. `q4ClampsTheOppositeExtreme` shows it with `[1.0, −1.0, 0, …]`: the scale is −0.125 and the second element decodes to −0.875.

### Real data

The two OLMoE files hold the same checkpoint at two precisions, which gives a measurement of what 4 bits cost. For the 126 non-zero rows among the first 128 rows of `token_embd.weight`, the cosine between the Q4_0 row and the Q8_0 row of the same token has mean 0.9931 and lowest 0.9872, and the largest RMSE is 0.0009.

## Four numbers for "how different"

P034's point is that one number is not enough, and `ErrorMetrics` computes four, each of which sees a different failure:

| Metric | Sees | Blind to |
| --- | --- | --- |
| cosine | direction: a wrong layout gives a low cosine | overall scale: `b = 3a` has cosine 1 |
| max absolute error | one outlier: a single wrong element | how many elements are wrong |
| RMSE | the typical size of the error | which element is wrong |
| argmax agreement | whether a decision (next token, expert) survives | everything else: `[0, 10, 0, 0]` and `[5, 6, 5, 5]` agree |

Two decisions are recorded in the code. Ties for the maximum go to the first index. A NaN is never the maximum, and any NaN makes the three numeric metrics NaN and `argmaxAgrees` false, so a vector full of NaNs cannot pass as agreement; a threshold test such as `max error <= 1e-4` is false for NaN as well.

**An erratum in the course.** P034's worked example says the argmax of `[1, 1]` is index 1, but its own rule says ties resolve to the first index, which makes it 0. With `a = [1, 2]` and `b = [1, 1]` the values are cosine 0.9487, max error 1, RMSE 0.7071, and argmax agreement **false**. `ErrorMetricsTests.courseExample` follows the stated rule.

## How the tests prove it

- **Byte-exact fixtures** (`FormatFixtureTests`) for all five formats, with every number worked out by hand next to the bytes: F16 subnormals, the largest finite half, ±infinity, −0 and NaN; BF16; a Q8_0 block and a two-block dot (124 and 6060); a Q4_0 block, a negative scale, and a two-block dot (48 and 2792).
- **Round trips and agreement** (`FormatRoundTripTests`): the bounds above; a block written by the quantizer is a fixed point (decode, quantize again, same bytes); the library decoders equal the independent reference decoders bit for bit; rows decode identically at every address alignment (GGUF fields are packed); every output element is written.
- **Rows of a tensor** (`FormatRowTests`): a hand-built `[64, 3, 2]` Q8_0 tensor shows that rows are numbered across the slabs of an expert tensor (plan C2), and that an undecodable tensor is refused instead of decoded wrongly.
- **Real data** (`FormatRealDataTests`):
  - *Q8_0 identity on SmolLM2.* Decode a row, quantize the result again with the transliteration of llama.cpp's quantizer, and compare with the file's bytes. Run over every row, that is 204,672 rows and 4,202,496 blocks in 211 tensors (every Q8_0 weight of the file), there is no difference. The default run samples 2,743 rows.
  - *Q4_0 against Q8_0 on OLMoE.* With the real layout the cosine is 0.9931 on average (lowest 0.9872); decoding the same Q4_0 bytes as adjacent pairs gives an average |cosine| of 0.067 (highest 0.163). This settles C4 on real data, not only on a hand-made fixture. Rows 0 and 126 of the embedding are exactly zero in both files, which says nothing about the layout, so they are checked separately (zero in both) and left out of the statistics.

### Bugs planted on purpose

A test that has never failed has not been shown to work. Twenty-three bugs were planted one at a time in the decoders, the metrics, the row addressing and `inspect`, and the whole M2 test set was run against each. The count is how many tests fail (a parameterized test counts once):

| Planted bug | Tests that fail |
| --- | --- |
| Q4_0: the course's adjacent-pair layout instead of GGUF's | 10 |
| Q4_0: two's-complement nibbles instead of offset-8 | 10 |
| Q4_0: offset 7 instead of 8 in the decoder | 10 |
| Q4_0: offset 7 instead of 8 on the low nibble, in the fused dot only | 2 |
| Q4_0: the fused dot pairs the high nibbles with `x[j + 1]` | 2 |
| Q4_0: the fused dot forgets the block scale | 2 |
| Q8_0: bytes read as unsigned | 10 |
| Q8_0: scale read from the end of the block | 13 |
| Q8_0: the fused dot forgets the block scale | 4 |
| BF16 shifted by 15 bits instead of 16 | 2 |
| F16 decoded as BF16 | 3 |
| Block scale decoded as BF16 instead of fp16 | 17 |
| Every integer read big-endian | 26 |
| A row longer than expected is accepted | 1 |
| The output size is not checked | crash |
| Q4_K claimed to have a CPU decoder | 2 |
| Metrics: ties go to the last index | 2 |
| Metrics: RMSE divides by n − 1 | 4 |
| Metrics: two zero vectors have cosine 0 | 1 |
| Metrics: a NaN is hidden by a later finite error | 1 |
| Metrics: a NaN against an all-zero vector gives cosine 0 | 1 |
| Row `r` starts one row late | crash |
| `inspect`: the undecodable-format warning is dropped | 1 |

Three things came out of this. The first run missed "a row longer than expected is accepted", because no test passed a long row; `rowsAreExactlyTheirSize` now does. Two bugs first appeared as crashes of the test-side reference encoder, which traps on a NaN (`Int8(NaN)`): garbage decoded values reached it. The tests now check that decoded values are finite before re-encoding them, so those bugs fail by name. And the two that remain crashes are the ones that read or write outside a buffer, where the trap *is* the detection (in a release build the same bug would silently read or write the wrong bytes).

## What went wrong on the way

- The array form of `dequantize(row:columns:)` allocated its output from `columns` before checking it, so `columns: -4` crashed the test process with "Can't construct Array with count < 0". The refusal test written for exactly this found it; the output is now sized after clamping and the checks refuse the call before anything is read.
- The first version of the OLMoE layout test failed with an adjacent-pair cosine of 1.0. The cause was the two all-zero rows: the cosine of two zero vectors is defined as 1, so they counted as a perfect match for the wrong layout. Zero rows are now checked and excluded.
- `ErrorMetrics` first gave a cosine of 0 for a NaN candidate against an all-zero reference: the rule for zero vectors was checked before the rule for NaN. Found by reading the code, not by a failing test. The fix and its assertion came together, and the assertion was then shown to fail when the fix is taken out (the last row of the table above).
- The plan's exit criterion "half a quantization step" was wrong as written (see above).

## Not covered yet

- Q6_K and Q4_K have no decoder. The OLMoE Q4_0 file contains one Q6_K tensor, so it can be inspected but not run until M9 (plan C10). `FormatRealDataTests.olmoeQ4Gap` records this and must be updated then.
- Nothing here has been compared with llama.cpp's output yet. The decoders are checked against the format definition, against bytes written by llama.cpp's quantizer, and against each other; agreement of logits with llama.cpp starts at M4.
- Speed. These are plain Double loops. The Metal kernels of M5 read the same bytes and are tested against these functions.
