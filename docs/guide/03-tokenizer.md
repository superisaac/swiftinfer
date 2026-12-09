# 03 · The tokenizer

Milestone M3 turns text into token IDs and back, the way the model's checkpoint says. A transformer only ever sees IDs. If they differ from the ones the checkpoint was trained with, the model is answering a different question, and nothing downstream can tell: the output is plausible and wrong (plan risk R1). So this milestone measures against an oracle, llama.cpp's own `llama-tokenize`, on 147 fixed texts per model, on random texts, and on every Unicode scalar.

**Course lessons:** P037 (byte-level BPE tokenization and detokenization).

## What exists after M3

| Path | What it is |
| --- | --- |
| `Sources/SwiftInfer/Tokenizer/Tokenizer.swift` | `Tokenizer`, loaded from a GGUF file: `encode(_:addSpecial:parseSpecial:missingBytes:)`, and the pieces below put together. |
| `Tokenizer/Vocabulary.swift` | Token texts, token types, BOS and EOS, and a lookup from the bytes of a text to its ID. |
| `Tokenizer/ByteUnicodeMap.swift` | GPT-2's table: the printable character that stands for each byte. |
| `Tokenizer/PreTokenizer.swift` | The two word-splitting rules the target models use (`olmo`, `smollm`) and the scalar classes they depend on. |
| `Tokenizer/SpecialTokenSplitter.swift` | Finds `<\|im_start\|>` and friends in the text before anything else happens. |
| `Tokenizer/BytePairEncoder.swift` | The merge table and the merge loop (a linked list and a priority queue). |
| `Tokenizer/Detokenizer.swift` | `decodeBytes`, strict `decode`, and the `StreamingDecoder` that never emits half a character. |
| `Tokenizer/TokenizerReport.swift` | The text of `swiftinfer tokenize`. |
| `Tests/SwiftInferTests/Support/LlamaOracle.swift` | Runs `llama-tokenize` and compares it with this library, thousands of texts per call. |
| `Tests/SwiftInferTests/Support/TokenizerSupport.swift` | The course's toy vocabulary in GPT-2 form, a rescanning reference BPE, and seeded random text. |
| `Tests/SwiftInferTests/Fixtures/` | `tokenizer-goldens.json` (llama.cpp's IDs for 147 texts per model) and `llama-unicode-classes.json` (llama.cpp's character classes). |
| `scripts/gen-tokenizer-goldens.py`, `scripts/gen-unicode-class-fixture.py` | Regenerate those two files. The tests need neither script nor Python. |

## Try it

```sh
swift build -c release
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf "It's 2024!  <|im_end|>"
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf "Hello" --ids      # [19556], llama-tokenize's format
.build/release/swiftinfer tokenize models/SmolLM2-135M-Instruct-Q8_0.gguf --info              # what the file's tokenizer contains
scripts/test.sh --filter Tokenizer                    # 121 tests: about 20 seconds in a debug build, with the models fetched
SWIFTINFER_EXHAUSTIVE=1 scripts/test.sh --filter TokenizerSweep   # every Unicode scalar, both models: about 2.5 minutes
```

The tests that need `llama-tokenize` (`brew install llama.cpp`) or a model file are skipped with a visible message when it is absent. The OLMoE checks need only the 2 MiB header copy: a tokenizer lives in the metadata.

The first command prints one line per token, with what each token is and what it writes:

```
      ID  TYPE          TOKEN TEXT                WRITES
    1589  normal        It                        "It"
     506  normal        's                        "'s"
     216  normal        Ġ                         " "
      34  normal        2                         "2"
      32  normal        0                         "0"
      34  normal        2                         "2"
      36  normal        4                         "4"
      17  normal        !                         "!"
     256  normal        ĠĠ                        "  "
       2  control       "<|im_end|>"              "<|im_end|>"

10 tokens from 22 bytes
```

Three things are visible here, and the rest of the chapter explains them. The space before `2024` is a token of its own, and each digit is one token: that is SmolLM2's pre-tokenizer. The two spaces before `<|im_end|>` became one token, `ĠĠ`: that is BPE. And `<|im_end|>` is one token, not the seven (`--no-parse-special` shows them) that its ten characters make as plain text: that is the special-token step. OLMoE, given the same text, writes ` 20` and `24` for the year, because it does not cut digits one by one.

## Text to IDs in three steps

```
text ──► 1. special tokens ──► 2. pre-tokenizer ──► 3. byte-level BPE ──► IDs
         "<|im_start|>" is      "Hello, world!" is    each word's UTF-8 bytes
         one token, found       cut into "Hello" ","  are merged, lowest rank
         by its literal text    " world" "!"          first, into tokens
```

BPE never merges across a cut. That is why steps 1 and 2 matter as much as the merge list: the same merges applied to differently cut words give different IDs.

### How a vocabulary writes bytes

A GGUF vocabulary is a list of strings, but a token can be one byte of a character (`0x98` is half of an emoji), and a string cannot hold half a character. GPT-2's answer is to give every byte a printable stand-in character. The 188 bytes that already are printable Latin-1 characters stand for themselves (`0x21` to `0x7E`, `0xA1` to `0xAC`, `0xAE` to `0xFF`), and the other 68 take U+0100, U+0101, … in byte order. So the space (`0x20`, the 33rd of the 68) is `Ġ` (U+0120) and the newline is `Ċ` (U+010A). The token `Ġworld` is the six bytes ` world`. `ByteUnicodeMap` is the whole table, 50 lines, and `TokenizerByteMapTests` checks it against an independent statement of the rule.

Token texts are compared as **bytes**, not as Swift `String`s. `String ==` is canonical equivalence (`"é"` equals `"e"` plus U+0301), so a dictionary keyed by `String` could treat two different tokens as one. The vocabulary is keyed by `[UInt8]`, and a duplicate text is a load error (`TokenizerError.duplicateToken`), where llama.cpp aborts.

### Step 1: special tokens

`SpecialTokenSplitter` looks for the literal text of every token whose type is unknown, control or user-defined, **longest text first**, so that a long token wins over a shorter one it contains. A match becomes its token ID; the text between matches goes on to step 2. Matches do not overlap, and text that has become a token is not searched again by the shorter ones.

The flag `parseSpecial` decides which of those are searched for. The plan assumed that `parseSpecial: false` turns the whole step off. **That is wrong, and the oracle showed it**: llama.cpp skips only the control and unknown tokens. User-defined tokens are still matched, which follows Hugging Face's "added tokens". It matters for OLMoE, whose 26 user-defined tokens are 23 runs of spaces (2 to 24 of them) and three markers such as `|||IP_ADDRESS|||`: eight spaces are one token whatever the flag says, and `llama-tokenize --no-parse-special` agrees. A chat template must therefore tokenize user text with `parseSpecial: false` and add the control tokens by ID (plan C14, refined here), and must not expect that to keep a literal `|||IP_ADDRESS|||` out of the prompt.

### Step 2: the pre-tokenizer

The GGUF key `tokenizer.ggml.pre` names the rule. The two target models use these, copied from llama.cpp's `llama-vocab.cpp`:

```
olmo:     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
smollm:   first  \p{N}   (every number scalar becomes a word of its own),
          then the expression above, on each piece that is left
```

Read the first expression as: a contraction, or an optional space and then a run of letters, or of numbers, or of everything that is neither white space nor a letter nor a number, or white space not followed by a non-space. The textbook GPT-2 expression has one more alternative, `|\s+`; llama.cpp's list leaves it out, so this code does too.

`PreTokenizer` is a hand-written scanner over **Unicode scalars**, about 70 lines, each branch quoting the part of the expression it implements. It is not `NSRegularExpression`: ICU has its own idea of `\s` and `\p{L}`, and no way to say "this piece ends here", which `smollm`'s second stage needs. And it works on scalars, never on Swift `Character`s: a `Character` is a grapheme cluster, and the expression knows nothing about clusters. The accent in `e` followed by U+0301 is not a letter (category Mn), so the expression cuts between them.

A few cuts, each worked out by hand from the expression and checked by `TokenizerPreTokenizerTests` (51 texts, run for both rules):

| Text | OLMo | SmolLM |
| --- | --- | --- |
| `Hello, world!` | `Hello` `,` ` world` `!` | the same |
| `it's` and `IT'S` | `it` `'s`, and `IT` `'` `S` (contractions are lower case only) | the same |
| `a  b` (two spaces) | `a` ` ` ` b` | the same: the run gives its last space to `b` |
| `trailing   ` | `trailing` `   ` | the same: at the end the whole run is one word |
| `x1y22z333` | `x` `1` `y` `22` `z` `333` | `x` `1` `y` `2` `2` `z` `3` `3` `3` |
| ` 42` | ` 42` | ` ` `4` `2` |

What counts as a letter, a number or white space is the one thing the scanner cannot take from the expression. `PreTokenizer.classify` asks the Swift standard library: letters are the categories Lu, Ll, Lt, Lm and Lo, numbers are Nd, Nl and No, and white space is the Unicode `White_Space` property. It is *not* C's `isspace`: U+001C to U+001F are not white space, U+0085 and U+00A0 are. See "Unicode versions" below for what this costs.

### Step 3: byte-level BPE

For each word: write its UTF-8 bytes as one token each, then repeatedly merge the adjacent pair with the lowest rank (the earliest line of `tokenizer.ggml.merges`), the leftmost if several pairs share that rank, until no pair has a merge. That is P037's rule, and `TokenizerBPETests` reproduces the course's worked example state by state (`the the` goes through `th`, `the`, ` the`, to the two tokens 259 and 260).

The course rescans every pair after every merge, which is quadratic in the length of the word. This code does what llama.cpp does: the symbols sit in a linked list, the candidate pairs in a binary heap ordered by (rank, left position), and a merge creates only two new candidates, the pairs with its two neighbours. A candidate whose symbols have since changed is *stale* and is skipped when it comes out of the heap. The cost is O(n log n): a word of 200,000 letters takes about a second in a debug build. Two decisions are worth seeing:

- **Merges are resolved to IDs when the file is loaded.** A line `"left right"` becomes the IDs of `left`, of `right`, and of the token whose text is `left` followed by `right`. A line that names a token that is not there, or whose joined text is not a token, is a load error. This is also the check the course asks for ("existence of left, right, and result tokens"), and both target vocabularies pass it. The merge loop then works on integers, and a stale candidate is detected by comparing IDs.
- **A pair listed twice keeps its first rank**, as in llama.cpp (`unordered_map::emplace` does not overwrite). Neither target file has one.

### A byte with no token

The course asks for an explicit policy for a byte the vocabulary cannot write, and `MissingBytePolicy` is it. OLMoE lacks only the 13 bytes that cannot occur in UTF-8 text (`0xC0`, `0xC1`, `0xF5` to `0xFF`), so no Swift `String` meets the question. SmolLM2 also lacks six control bytes (`0x04`, `0x06`, `0x13`, `0x14`, `0x16`, `0x1D`) and `0xF1`, `0xF2`, the first byte of the characters in planes 4 to 11, 21 in all. With `.error`, the default, such a text is a `TokenizerError.byteNotInVocabulary`: a dropped byte is a prompt that silently changed. With `.skip`, the byte is dropped as llama.cpp does, but it **stays between its neighbours while merging**, so they cannot merge across it. `swiftinfer tokenize --skip-missing-bytes` is `.skip`, and the oracle tests use it.

## Decoding

Three levels, because the pieces fit together this way:

| Call | Does | Fails when |
| --- | --- | --- |
| `decodeBytes(ids)` | Token IDs to bytes. Lossless. A token may hold half a character. | An ID outside the vocabulary. |
| `decode(ids)` | Those bytes as a `String`. Strict. | The bytes are not UTF-8: the error carries the offset of the first bad byte. |
| `makeStreamingDecoder()` | For generation: tokens arrive one at a time, and an emoji is often three or four of them. | An ID outside the vocabulary. |

The streaming decoder holds back the start of a character until the rest arrives, and emits U+FFFD, one per maximal invalid subsequence, for bytes that can never become valid. The concatenation of everything it returns equals `String(decoding: allBytes, as: UTF8.self)` however the tokens split the bytes, and a property test checks that on random bytes and on real tokens. "Could still become valid" is decided by the second byte too: `E0` may be followed only by `A0` to `BF`, `ED` by `80` to `9F` (no surrogates), `F0` by `90` to `BF`, `F4` by `80` to `8F` (nothing above U+10FFFF). Anything else is not held back, because it would be waited for in vain.

What a token writes follows llama.cpp's `token_to_piece`:

| Type | Writes |
| --- | --- |
| normal | its stand-in characters mapped back to bytes |
| user-defined | its text, always |
| control, unknown | its text if `renderSpecial`, nothing otherwise |
| unused, byte, undefined | nothing |

`renderSpecial` has llama.cpp's polarity, where the course's `skipSpecialTokens` has the opposite one. A round trip, `decode(encode(text, …), renderSpecial: true)` giving the text back byte for byte, holds in both parse modes.

## The two vocabularies

| | SmolLM2-135M-Instruct | OLMoE-1B-7B-0924-Instruct |
| --- | --- | --- |
| `tokenizer.ggml.pre` | `smollm` | `olmo` |
| Tokens | 49,152 | 50,304 |
| Distinct merge pairs | 48,900 | 50,009 |
| Token types | normal 49,135; control 17 (IDs 0 to 16) | normal 50,252; control 3; user-defined 26; unused 23 |
| BOS, EOS | 1 `<\|im_start\|>`, 2 `<\|im_end\|>` | 50279 `<\|endoftext\|>` for both |
| Adds BOS or EOS to a text | no, no | no, no |
| Bytes with no token | 21 | 13 |
| `Hello` | 19556 | 12092 |

Neither model asks for a BOS token to be added, so `encode("Hello")` is the single ID of `Hello`. `swiftinfer tokenize FILE --info` prints all of this and lists every token that is matched in the text.

## Unicode versions: a known limitation

The scalar classes come from the Swift standard library, which carries its own copy of the Unicode data. llama.cpp generated a table of its own. They need not be the same Unicode version, and they are not:

- This Swift (6.4.2 on macOS 26.6.2) has **Unicode 17.0**. Swift has no call that says so; the version is the newest `age` of any scalar, and `tokenize --info` prints it.
- llama.cpp's table at the pinned commit is **Unicode 15.1**. Its generated `src/unicode-data.cpp` has U+2EBF0 (CJK Extension I, added in 15.1) as a letter and U+1C89 (a Cyrillic letter added in 16.0) as unassigned. (The same file's normalization tables say 16.0.0; they come from another step of the generator, and the tokenizer does not use them.)

`TokenizerUnicodeTests` compares the two for every one of the 1,112,064 scalars, against `llama-unicode-classes.json`, a fixture extracted from that file by `scripts/gen-unicode-class-fixture.py`. White space is **identical**. Letters and numbers are identical on every scalar the table assigns. They differ on **9,039 scalars**, 8,946 letters and 93 numbers, all assigned in Unicode 16.0 or 17.0: here they are letters or numbers, there they are unassigned, which is the class "everything else". The test fails on any difference anywhere else.

A different class changes the IDs only where the cut it moves matters to a merge, and in a byte-level vocabulary that is rare outside Latin. The sweep below passed for all 1,112,064 scalars before the difference was found, because none of its five contexts had the right shape. The 9,039 scalars were then probed in 22 contexts each (alone, doubled, tripled, next to letters, digits, symbols, spaces, newlines and other scripts), 198,858 texts per model:

- **OLMoE: no text differs.**
- **SmolLM2: 93 texts differ, exactly the 93 new numbers after two spaces.** SmolLM2 cuts every number scalar into a word of its own before anything else. A number that llama.cpp's table does not know is not cut there. So for two spaces followed by U+10D40 (GARAY DIGIT ZERO, Unicode 16.0), llama.cpp sees two spaces and a symbol. It cuts them as one space and then a space with the symbol, and writes `[216, 216, 187, 234, 130, 218]`: two tokens `Ġ`, then the four bytes of the character. This library cuts the digit out first, so the two spaces are a word of their own, and it writes `[256, 187, 234, 130, 218]`: one token `ĠĠ`, then the four bytes. Both decode to the same text.

`TokenizerUnicodeTests.newNumberAfterTwoSpaces` pins the example, and the live oracle test requires that the texts which differ are exactly this set, so any other difference fails it.

It is kept, not fixed, on purpose. The table is Unicode 15.1 and will go stale in its turn, and for a character the model's own tokenizer never saw there is no right answer to agree with. Reading the standard library keeps the scanner short and needs no data file the reader cannot check. The cost is that the same text may be cut differently on a macOS with older Unicode data. If exact agreement with llama.cpp at this commit is ever needed, the fixture already holds its ranges.

## How the tests prove it

The whole suite is now 207 tests in 24 suites (86 in 11 before M3), and 121 tests in 13 suites are the tokenizer's. It passes on both supported toolchains, Xcode 27.2 (Swift 6.4.2) and the Command Line Tools (Swift 6.4), with the library and the tests built with warnings as errors. Ten of the tests call `llama-tokenize`; two more, the sweeps, also need `SWIFTINFER_EXHAUSTIVE=1`. The rest need no tool. Each kind answers a different doubt:

- **Hand-derived expectations.** The pre-tokenizer cases above, the course's BPE fixture with its exact IDs and states, the special-token order, and the decoding rules. Each was worked out from the rule before the code was run.
- **An independent reference.** `ReferenceBPE` works on token *texts* as llama.cpp does and rescans every pair after every merge as P037 does; the library works on IDs with a heap. They share no code, and agree on 3,000 random words of the toy vocabulary and on every word of 400 random texts and 2,000 random byte strings, for each real vocabulary.
- **Golden vectors.** `tokenizer-goldens.json` holds `llama-tokenize`'s IDs for 87 hand-written texts and 60 seeded random ones per model (the texts cover ASCII and code, contractions, digits, spaces and runs of spaces, newlines, tabs, accents, scripts with combining marks, CJK, emoji and emoji sequences, and the special tokens of both models), once with special tokens parsed and once without. All match, and every text round-trips.
- **The oracle, live.** 600 random texts per model, 19 special-token texts in both parse modes, the eight very long texts (20,000 to 225,000 characters), and the new-character probe above: about 15 seconds in all. Many texts go to `llama-tokenize` in one call, joined by `<|endoftext|>`: llama.cpp cuts at a control token before it pre-tokenizes, so the pieces are independent, and the output is split at that token's ID.
- **Every Unicode scalar.** `SWIFTINFER_EXHAUSTIVE=1`: each of the 1,112,064 scalars alone and in four contexts, 5,560,320 texts per model, one oracle call per core at a time. **0 texts differ, for both models** (142 s and 149 s on the final code, the two models running side by side). U+0000 is included: `llama-tokenize --stdin` passes a NUL byte through.
- **Properties on real tokens.** Round trip, streaming equals whole decoding (and holds back bytes often enough to mean something), the merge loop against the reference, a control token as a barrier, random scalars of every plane (SmolLM2 with `.skip`: the bytes it can write survive and the others are dropped), and a few very long texts.
- **Cutting by byte offsets.** The scanner works on scalars and BPE on bytes, so `Tokenizer` converts between them with a running byte count. `TokenizerBPETests` checks the length it counts for each of the 1,112,064 scalars against Swift's own UTF-8 encoding, and sends the first and last scalar of every length (U+007F, U+0080, U+07FF, U+0800, U+FFFF, U+10000, U+10FFFF) through `encode`: alone, inside a word, and after a special token.
- **Character classes against llama.cpp's table**, as above.

### Bugs planted on purpose

A test that has never failed has not been shown to work, and these tests passed the first time they ran. So 63 bugs were planted, one at a time, in a copy of the library: in the byte map, the pre-tokenizer, the merge table and the merge loop, the special-token search, the encoder, the decoders and the vocabulary loader. The whole tokenizer test set was run against each, and the count is how many tests fail (a parameterized test counts once). **All 63 are caught by a named test failure**, none needed a crash or a timeout to be noticed, and none depends on the live `llama-tokenize` tests: the committed golden vectors and the hand-derived tests catch every one of them without llama.cpp installed. The counts run from 1 to 56, with a median of 5.

| Planted bug | Tests that fail |
| --- | --- |
| Byte map: the 68 unprintable bytes start at U+0101 instead of U+0100 | 56 |
| Byte map: 0xAD (soft hyphen) stands for itself | 31 |
| Byte map: 0x7F (DEL) stands for itself | 37 |
| Byte map: 0xAC is treated as unprintable, which shifts every later stand-in | 35 |
| Pre-tokenizer: 'd is not a contraction | 6 |
| Pre-tokenizer: 'S (upper case) is a contraction | 2 |
| Pre-tokenizer: 'll is not a contraction | 6 |
| Pre-tokenizer: a contraction at the very end of a piece is not recognized | 6 |
| Pre-tokenizer: any white space, not only the ASCII space, may start a word | 6 |
| Pre-tokenizer: a white space run at the end of the text gives back its last scalar | 12 |
| Pre-tokenizer: combining marks count as letters | 8 |
| Pre-tokenizer: letter numbers and other numbers (Roman numerals, fractions) are not numbers | 6 |
| Pre-tokenizer: U+001C to U+001F count as white space (C's isspace) | 3 |
| Pre-tokenizer: SmolLM's two expressions run in the wrong order | 5 |
| Pre-tokenizer: SmolLM does not cut digits one by one | 6 |
| Pre-tokenizer: OLMo cuts digits one by one | 5 |
| Pre-tokenizer: the ASCII fast table says the vertical tab is not white space | 4 |
| Pre-tokenizer: a space does not attach to a following run of symbols | 7 |
| BPE: the highest rank merges first | 18 |
| BPE: equal ranks: the rightmost pair merges first | 9 |
| BPE: a pair is stale only if a symbol was removed, not if it changed | 22 |
| BPE: a pair listed twice takes its last rank | 1 |
| BPE: after a merge the pair with the left neighbour is not offered | 21 |
| BPE: after a merge the pair with the right neighbour is not offered | 24 |
| BPE: a skipped byte is removed, so its neighbours can merge across it | 3 |
| BPE: a word of one skipped byte returns the placeholder | 7 |
| BPE: the placeholder of a skipped byte is returned as a token | 5 |
| BPE: the priority queue ignores the right child when it sifts down | 13 |
| Merge table: a merge line's separator is searched from the first byte, not the second | 1 |
| Merge table: a merge line is split at its last space, not its first | 1 |
| Special tokens: the shortest special token is searched first | 8 |
| Special tokens: equal-length special tokens: the higher ID is searched first | 1 |
| Special tokens: with parseSpecial false, user-defined tokens are not matched either | 3 |
| Special tokens: with parseSpecial false, control tokens are still matched | 7 |
| Special tokens: matches may overlap | 23 |
| Special tokens: a match that fills its fragment exactly is missed | 13 |
| Special tokens: a match at the very end of a fragment is missed | 15 |
| Decoding: control tokens render only when they should not | 7 |
| Decoding: user-defined tokens render only with renderSpecial | 1 |
| Decoding: the streaming decoder never holds back the start of a character | 9 |
| Decoding: E0 followed by 80...9F counts as the start of a character | 1 |
| Decoding: ED followed by A0...BF (a surrogate) counts as the start of a character | 1 |
| Decoding: F0 followed by 80...8F counts as the start of a character | 1 |
| Decoding: F4 followed by 90...BF (above U+10FFFF) counts as the start of a character | 1 |
| Decoding: a character that is complete is held back as if it were not | 4 |
| Decoding: finish() does not empty the decoder | 1 |
| Decoding: decode is lossy instead of strict | 3 |
| Decoding: a character that is not a byte stand-in is dropped | 1 |
| Decoding: unused tokens write their text | 2 |
| Decoding: the offset of the first invalid byte is one too large | 2 |
| Tokenizer: BOS is added even when addSpecial is false | 3 |
| Tokenizer: EOS is added even when the file says add_eos_token false | 15 |
| Tokenizer: U+0080 is counted as one byte | 6 |
| Tokenizer: U+0800 is counted as two bytes | 2 |
| Tokenizer: U+10000 is counted as three bytes | 2 |
| Tokenizer: a SentencePiece model is accepted as byte-level BPE | 2 |
| Vocabulary: an empty token is named with the wrong ID | 1 |
| Vocabulary: two tokens with one text are accepted | 1 |
| Vocabulary: a BOS or EOS ID equal to the vocabulary size is accepted | 1 |
| Vocabulary: add_bos_token without a BOS token is accepted | 1 |
| Vocabulary: a token type the file invents is taken as normal | 1 |
| Vocabulary: tokens of type unknown are not matched in the text | 2 |
| Vocabulary: a token_type array one entry short is accepted | 1 |

Four things came out of this.

- **Two bugs survived the first run, so two tests were weaker than they looked.** The first run had 61 bugs. Counting U+0800 as two bytes, or U+10000 as three, was not noticed at all, and counting U+0080 as one byte was noticed only by random-text tests that happened to contain that scalar. A wrong length at one of the four UTF-8 length boundaries moves the cut points of a text only if the text holds exactly that scalar, and the sweep that would find it is opt-in. Two tests now cover it: the length counted for every one of the 1,112,064 scalars, and the first and last scalar of each length sent through `encode`. Each of the two fails for all three bugs (the three rows that say "is counted as").
- **A test that could not tell two rules apart.** `mergeSeparator` only checked that a malformed merge line throws *something*. Reading it while planning the bugs showed that searching for the separator from the first byte, or splitting at the last space, would pass it. Both were added as bugs, and the test now pins the exact error; it is the only test that fails for either. The old test was not run against them, so that it would have passed is a reading, not a measurement.
- **Seventeen of the 63 are caught by exactly one test.** Those are the places where a single test is the whole defence, among them the four ranges of the UTF-8 continuation rule in the streaming decoder, the first-rank rule for a pair listed twice, the six vocabulary checks that have no other test, and the two merge-separator rules. A second test in front of any of them would be cheap.
- **The counts say what a bug touches.** A wrong byte map fails 31 to 56 tests, because every token of the real vocabularies goes through it. A wrong rule for `'d` fails 6, the tests that contain that contraction. A decoder detail such as the range after `E0` fails 1, because only one test builds that byte sequence.

## What went wrong on the way

- **A check that hid the problem.** The first golden generator was meant to be ASCII only, with every other character written as an escape. I typed some literally, and a scan that used Python's `splitlines()` did not find them, because `splitlines()` also splits at U+2028, U+2029 and U+0085, and the scan saw each of those as the end of a line. The script now converts every non-ASCII character mechanically and asserts that the file is ASCII.
- **`String.contains` compares Characters.** The oracle batches texts with `<|endoftext|>` between them, and the first random test failed with one piece too many: a random text had `<|endoftext|>` followed by a combining mark, where the `>` and the mark are one `Character`, so the filter `text.contains("<|endoftext|>")` said no and llama.cpp, which cuts bytes, said yes. The filter is now `containsBytes(of:)`, and `compare` refuses a text that contains the separator. The same trap is why round trips compare bytes: `String ==` would call a changed but canonically equivalent scalar sequence equal.
- **A sweep can pass while the tokenizers differ.** See "Unicode versions": all 5.5 million texts per model agreed, and a real difference was still there. What the sweep shows is that the IDs agree in the contexts it tried.
- **The plan's special-token assumption was wrong** (`parseSpecial: false` still matches user-defined tokens). Reading llama.cpp's source suggested it; running `llama-tokenize --no-parse-special` on `|||IP_ADDRESS|||` and on eight spaces confirmed it.
- **SmolLM2 cannot write every string.** `--info` showed 21 bytes without a token, which no earlier plan had mentioned, and led to `MissingBytePolicy`.

## Deliberate differences from llama.cpp

| llama.cpp | Here | Why |
| --- | --- | --- |
| Two tokens with one text abort the load. | `duplicateToken` error. | A typed error, with both IDs. |
| A merge line that is malformed, or whose joined text is not a token, is tolerated. | `invalidMerge` error with its index and reason. | The course asks for the check. |
| A byte with no token is dropped. | `.error` by default; `.skip` is llama.cpp's behaviour. | A silently changed prompt is the worst failure. |
| A normal token with a character that is not a byte stand-in decodes to `[UNK_BYTE_0x…` and its text. | Its UTF-8 text. | Cannot happen in a well-formed vocabulary; neither target has one. |
| `llama_detokenize` can clean up spaces (`" ."` becomes `"."`; on for OLMoE). | Not done. | It would break `decode(encode(text)) == text`. |
| Special tokens have optional lstrip and rstrip. | Not implemented. | llama.cpp sets them only for other model families. |
| Equal-length special tokens are ordered by `std::sort`: unspecified. | The lower ID first. | Two such tokens can compete only if they overlap in the text, which neither vocabulary allows. |
| Letter and number classes from a Unicode 15.1 table. | From the Swift standard library (17.0 here). | See "Unicode versions". |

## Not covered yet

- Chat templates. A chat prompt is special tokens by ID plus text tokenized with `parseSpecial: false` (plan C14); the presets are M6.
- Other tokenizer families (SentencePiece, WordPiece) and other `tokenizer.ggml.pre` names are refused by name, with the supported ones in the message. Adding one means adding a case to `PreTokenizer`.
- Speed. The merge loop is O(n log n), and eight texts of 20,000 to 225,000 characters are tokenized and decoded in under 2 seconds together (they run in parallel) in a debug build, which is plenty for a prompt. Nothing here has been tuned.

## Read the code in this order

1. `ByteUnicodeMap.swift`: the whole table in 50 lines.
2. `PreTokenizer.swift`: the expression and the scanner, branch for branch.
3. `BytePairEncoder.swift`: the merge table, then the loop.
4. `SpecialTokenSplitter.swift` and `Tokenizer.swift`: how the three steps fit.
5. `Detokenizer.swift`: bytes, text, and the streaming decoder.
6. `Tests/SwiftInferTests/TokenizerBPETests.swift`, then `TokenizerPreTokenizerTests.swift`: what is promised, with the course's numbers.
