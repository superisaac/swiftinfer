# 01 · The GGUF reader

Milestone M1 reads a model file's header: what the model is called, how it is built, how its tokenizer is set up, and where each weight tensor lives. It does not read a single weight. That is the point: the 7 GB OLMoE header opens in about 10 milliseconds because the weights stay on disk until something asks for them.

**Course lessons:** P036 (parse a model weight format, and trust nothing in it), P002 (bytes, offsets, alignment).

## What exists after M1

| Path | What it is |
| --- | --- |
| `Sources/SwiftInfer/GGUF/MappedFile.swift` | A read-only `mmap` of a whole file, with bounds-checked loads. One of the two places in the project that touch unsafe pointers. |
| `Sources/SwiftInfer/GGUF/ByteReader.swift` | A cursor over the mapping. Every read checks that the bytes exist first. |
| `Sources/SwiftInfer/GGUF/GGUFFile.swift` | The parser: header, typed metadata, tensor directory, and the validation order. |
| `Sources/SwiftInfer/GGUF/GGUFValue.swift`, `TensorInfo.swift`, `GGUFError.swift` | What the parser returns, and every way it can refuse. |
| `Sources/SwiftInfer/Formats/GGMLType.swift` | The 36 element formats a tensor can have, with block size and bytes per block. Only sizes for now; M2 adds decoding. |
| `Sources/SwiftInfer/GGUF/GGUFInspect.swift` | The text behind `swiftinfer inspect`. |
| `scripts/fetch-models.sh` | Downloads the pinned model files and verifies size and SHA-256. |
| `Tests/SwiftInferTests/Support/GGUFBuilder.swift` | A GGUF **writer** for tests, so every good and bad file is built on purpose. |

## Try it

```sh
scripts/fetch-models.sh get smollm2-135m-q8          # 138 MiB, verified against a pinned SHA-256
scripts/fetch-models.sh headers olmoe-q8 olmoe-q4    # 2 MiB each: the OLMoE headers, as sparse files of the true size
swift build -c release
.build/release/swiftinfer inspect models/SmolLM2-135M-Instruct-Q8_0.gguf
.build/release/swiftinfer inspect models/SmolLM2-135M-Instruct-Q8_0.gguf --tensors --metadata
scripts/test.sh
```

## The file in one screen

A GGUF file is little-endian, with fields packed one after another and no alignment between them, except one place:

```
"GGUF" | version u32 | tensor_count u64 | metadata_count u64
metadata_count × ( key | value type u32 | value )
tensor_count   × ( name | n_dims u32 | dims u64 × n_dims | ggml type u32 | offset u64 )
zero padding up to the next multiple of the alignment        <- the data section starts here
tensor data, each tensor starting at a multiple of the alignment
```

A *string* is a 64-bit length followed by that many UTF-8 bytes. The alignment is 32 unless `general.alignment` says otherwise. Tensor offsets are counted from the start of the data section, not from the start of the file.

The smallest interesting file has one metadata entry and one tensor, and is 352 bytes. `GGUFReaderTests.handAssembled` spells it out byte by byte, with no code from the library, so it pins the reader to the spec:

| Bytes | Field | Value |
| --- | --- | --- |
| 0 to 3 | magic | `47 47 55 46`, the text "GGUF" |
| 4 to 7 | version | 3 |
| 8 to 15 | tensor count | 1 |
| 16 to 23 | metadata count | 1 |
| 24 to 34 | key | length 3, then `a.b` |
| 35 to 42 | value | type 4 (uint32), then 7 |
| 43 to 51 | tensor name | length 1, then `t` |
| 52 to 75 | tensor shape | 2 dimensions: 32 and 2, type 0 (F32) |
| 76 to 83 | tensor offset | 0 |
| 84 to 95 | padding | 12 zero bytes, because the next multiple of 32 after 84 is 96 |
| 96 to 351 | data | 32 × 2 floats × 4 bytes = 256 bytes |

Everything the reader reports follows from these rules. The tensor directory ends at byte 84, the data starts at 96, and the tensor occupies bytes 96 to 351, which is the end of the file.

## The trust order

Every number in the header is a claim made by whoever produced the file. The parser uses a number only after the check that guards it, in this order (P036):

1. **Magic, then version.** A file that starts with `<!DO` is an HTML error page saved under the model's name; one that starts with `vers` is a Git LFS pointer. The message says so. Only version 3 is accepted. A version field that reads as 1, 2 or 3 once its bytes are swapped is reported as big-endian, because the format cannot say which byte order it uses.
2. **Counts.** Each metadata entry takes at least 13 bytes and each tensor entry at least 24. A count the remaining bytes cannot hold is rejected before anything is allocated or looped over.
3. **Metadata.** Every string length and array length is compared with the bytes that remain, then bytes are read. Arrays are limited to 4 levels of nesting and 2^24 elements, so a small crafted file cannot ask for gigabytes of memory.
4. **Tensor entries.** A tensor's byte count is a product of numbers from the file, so every multiplication reports overflow. A row must be a whole number of blocks.
5. **Alignment, then the data start.** `general.alignment` must be a `uint32` that is a nonzero multiple of 8.
6. **Positions.** Each tensor's offset must be a multiple of the alignment, and its range must end inside the file. Only then is it converted to an absolute offset. Finally the ranges are sorted and must not overlap.

Nothing in this path can trap. Every failure is a thrown `GGUFError` with a message that names the tensor or key and the numbers involved, for example, for the first 100,000,000 bytes of the SmolLM2 file: `tensor 'blk.25.ffn_down.weight' would end at byte 100574560, past the end of the 100000000-byte file (truncated download?)`.

## How the tests prove it

- **The corruption matrix** has 52 damaged files, each built to hit one `GGUFError` case. A separate test fails if any case of `GGUFError` is not reached by some entry, and the test helper's `switch` over the cases is exhaustive, so adding a case without teaching the tests stops the build.
- **The truncation sweep** cuts the sample file at every byte, one at a time, and requires a typed error for every length except the full one. The same sweep runs on the first 4 KiB of the real SmolLM2 file.
- **The mutation sweep** sets every byte of the header to five different values and requires either a valid file or a typed error. It is a crash detector: a trap kills the test process.
- **Offsets above 4 GiB** use a sparse file (20 KiB of disk when built the same way by hand, measured) with a tensor at an absolute offset above 2^32. A decoy tensor sits exactly 4 GiB earlier, so a reader that kept only 32 bits of the offset would land on it. This is the CPU half of the plan's layer 1c; the GPU half needs the weight store from M5.
- **Known answers** open the three pinned model files and compare about 30 values per file with the numbers written into plan section 4.2 before this reader existed. The two OLMoE files are checked through header-only sparse copies, which is sound because the parser never reads tensor data, and because the invariant `data start + last tensor end == file size` is checked against the real size.

A test that has never failed proves little, so the parser was **broken on purpose** five times and the tests were run each time:

| Planted bug | What the tests did |
| --- | --- |
| Keep only 32 bits of a tensor's offset | The above-4-GiB test failed: the real tensor landed on the decoy, which the overlap check reported. |
| Skip the overlap check | The two overlap cases and the test of the overlap message failed. |
| Skip the "ends inside the file" check | The test process **crashed** converting an out-of-range offset to `Int`: the range check also guards that conversion, which is why it comes before it. |
| Accept any byte as a boolean | The "boolean byte 2" case failed. |
| Skip the alignment padding | 16 tests failed, including the known answers for OLMoE Q4_0 and the real-file `inspect` check. |

## Measured results

| | SmolLM2 Q8_0 | OLMoE Q8_0 | OLMoE Q4_0 |
| --- | --- | --- | --- |
| Metadata keys / tensors | 37 / 272 | 38 / 195 | 38 / 195 |
| Tensor directory ends at byte | 1,785,944 | 1,782,235 | 1,782,235 |
| Data starts at byte | 1,785,952 | 1,782,240 | 1,782,240 |
| Parse time, release build, 8 runs | 9.4 to 9.6 ms (outliers 18.4, 20.8) | 8.6 to 9.1 ms (outlier 10.6) | 8.5 to 8.9 ms (outlier 10.0) |

The metadata arrays hold about 147,000 elements in SmolLM2 (49,152 tokens, 49,152 token types, 48,900 merges, one language) and about 150,000 in OLMoE. Parsing them eagerly costs about 60 nanoseconds an element (the whole parse time divided by the element count; the tensor directory is a small part of it), so the plan's "parse lazily if slow" fallback is not needed. The times were measured on the header-only copies of the OLMoE files, which have the same header as the real ones.

## Surprises worth knowing

- **A filter that matches nothing passes.** `swift test --filter M1` ran no tests, printed one warning line and exited 0. `--filter` matches Swift type and function names, not the display names in the output. `scripts/test.sh` now turns "no matching test cases" into a failure, and repeats the number of skipped tests at the end.
- **OLMoE has no `rope.dimension_count`.** SmolLM2 has 64; OLMoE's header does not carry the key at all. M4 must fall back to the head dimension (128) and check that against llama.cpp. This was not in the plan's table before M1.
- **The sparse OLMoE files are not models.** They have the right size and the right header, so everything about the directory can be checked, but any read of weight data returns zeros. Only the M7 and M9 downloads (`fetch-models.sh get`) are usable models.
- **Swift Testing wants a literal for the message.** `#expect(x, someString)` does not compile because the message is a `Comment`, not a `String`. Write `"\(someString)"`.
- **A compiler complaint with no useful location.** A closure `{ try GGUFFile(path: p) }` passed to a helper inside a test closure produced `function type mismatch` from the compiler's SIL verifier. Moving the call into a small `do`/`catch` helper function made it go away.

## Read the code in this order

1. `GGUF/GGUFFile.swift`: the layout comment and the six numbered steps in `init(file:)`.
2. `GGUF/ByteReader.swift` and `GGUF/MappedFile.swift`: how a read is made safe.
3. `GGUF/GGUFError.swift`: the list of ways a file can be wrong.
4. `Tests/SwiftInferTests/GGUFReaderTests.swift`: the hand-assembled file.
5. `Tests/SwiftInferTests/GGUFCorruptionTests.swift`: the matrix.
6. `GGUF/GGUFInspect.swift`: how the header becomes a report, and why it escapes control characters before printing.
