// M3 tests, part 8: random text on the two real tokenizers.
//
// The golden vectors fix 147 texts per model against llama.cpp. These tests widen the net without needing llama.cpp, with
// properties that must hold for any text:
//
//   round trip     decode(encode(text)) is the text, byte for byte, with special tokens parsed or not
//   streaming      decoding token by token gives what decoding all at once gives, even when tokens split characters
//   merge loop     the library's priority-queue merge equals a rescanning reference that shares no code with it
//   barrier        a control token between two texts cuts them apart: encode(a + sep + b) == encode(a) + [sep] + encode(b)
//   scalars        random scalars of every plane, including the ones SmolLM2 has no byte token for
//   long input     a few very long texts, which must finish and still round-trip
//
// Seeds are fixed, so a failure repeats exactly. Texts are compared as bytes: Swift's `==` on String is canonical
// equivalence ("é" equals "e" + U+0301), which is not what a round trip promises.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · random text on the real tokenizers")
struct TokenizerFuzzTests {
    /// How many random texts each property sees.
    static let rounds = 400

    private func bytes(_ text: String) -> [UInt8] { Array(text.utf8) }

    // MARK: Round trip

    @Test("SmolLM2: decode(encode(text)) is the text, parsed or not", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2RoundTrip() throws { try roundTrip(.smolLM2Q8, seed: 1001) }

    @Test("OLMoE: decode(encode(text)) is the text, parsed or not", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeRoundTrip() throws { try roundTrip(.olmoeQ8, seed: 1002) }

    private func roundTrip(_ model: PinnedModel, seed: UInt64) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        var fuzzer = TextFuzzer(seed: seed)
        for round in 0..<Self.rounds {
            let text = fuzzer.text()
            for parseSpecial in [true, false] {
                let ids = try tokenizer.encode(text, addSpecial: false, parseSpecial: parseSpecial)
                let decoded = try tokenizer.decodeBytes(ids, renderSpecial: true)
                #expect(decoded == bytes(text), "round \(round), parseSpecial \(parseSpecial): \(text.debugDescription)")
            }
        }
    }

    // MARK: Streaming

    @Test("SmolLM2: streaming decode equals whole decode", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Streaming() throws { try streaming(.smolLM2Q8, seed: 1003) }

    @Test("OLMoE: streaming decode equals whole decode", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeStreaming() throws { try streaming(.olmoeQ8, seed: 1004) }

    private func streaming(_ model: PinnedModel, seed: UInt64) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        var fuzzer = TextFuzzer(seed: seed)
        var heldBack = 0
        for round in 0..<Self.rounds {
            let text = fuzzer.text()
            let ids = try tokenizer.encode(text, addSpecial: false)
            for renderSpecial in [true, false] {
                var stream = tokenizer.makeStreamingDecoder(renderSpecial: renderSpecial)
                var streamed = ""
                for id in ids {
                    streamed += try stream.append(id)
                    if stream.pendingByteCount > 0 { heldBack += 1 }
                }
                streamed += stream.finish()
                let whole = String(decoding: try tokenizer.decodeBytes(ids, renderSpecial: renderSpecial), as: UTF8.self)
                #expect(bytes(streamed) == bytes(whole), "round \(round), renderSpecial \(renderSpecial): \(text.debugDescription)")
            }
        }
        // The property is only worth something if real tokens do split characters, so the decoder has to hold bytes back.
        #expect(heldBack > 0, "no token ever ended inside a character, so this test never exercised the hold-back")
    }

    @Test("SmolLM2: streaming equals whole decode on arbitrary token sequences, valid UTF-8 or not",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2StreamingArbitrary() throws { try streamingArbitrary(.smolLM2Q8, seed: 1005) }

    @Test("OLMoE: streaming equals whole decode on arbitrary token sequences, valid UTF-8 or not",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeStreamingArbitrary() throws { try streamingArbitrary(.olmoeQ8, seed: 1006) }

    private func streamingArbitrary(_ model: PinnedModel, seed: UInt64) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        let byteTokens = (0..<256).compactMap { tokenizer.vocabulary.id(forBytes: ByteUnicodeMap.utf8ForByte[$0]) }
        var random = SplitMix64(seed: seed)
        var invalid = 0
        for round in 0..<1_500 {
            // Half single-byte tokens (so that broken UTF-8 is common), half any token at all.
            let ids = (0..<Int(random.next() % 12) + 1).map { _ -> Int in
                random.next() % 2 == 0
                    ? byteTokens[Int(random.next() % UInt64(byteTokens.count))]
                    : Int(random.next() % UInt64(tokenizer.vocabulary.count))
            }
            for renderSpecial in [true, false] {
                let raw = try tokenizer.decodeBytes(ids, renderSpecial: renderSpecial)
                var stream = tokenizer.makeStreamingDecoder(renderSpecial: renderSpecial)
                var streamed = ""
                for id in ids { streamed += try stream.append(id) }
                streamed += stream.finish()
                #expect(bytes(streamed) == bytes(String(decoding: raw, as: UTF8.self)), "round \(round): \(ids)")
                if (try? tokenizer.decode(ids, renderSpecial: renderSpecial)) == nil { invalid += 1 }
            }
        }
        #expect(invalid > 100, "only \(invalid) sequences were invalid UTF-8; the property was not tested on broken input")
    }

    // MARK: Merge loop against the reference

    @Test("SmolLM2: the merge loop equals the rescanning reference, word by word", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2MergeLoop() throws { try mergeLoop(.smolLM2Q8, seed: 1007) }

    @Test("OLMoE: the merge loop equals the rescanning reference, word by word", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeMergeLoop() throws { try mergeLoop(.olmoeQ8, seed: 1008) }

    private func mergeLoop(_ model: PinnedModel, seed: UInt64) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        // The reference reads the texts and merge lines as the file has them; it never sees the library's tables.
        let reference = ReferenceBPE(texts: tokenizer.vocabulary.texts, mergeLines: try LoadedTokenizers.mergeLines(model))

        var words: [[UInt8]] = []
        var fuzzer = TextFuzzer(seed: seed)
        for _ in 0..<Self.rounds { words += tokenizer.words(of: fuzzer.text()) }
        // Long natural words, with and without the leading space the pre-tokenizer attaches.
        for text in ["internationalization", "Donaudampfschifffahrtsgesellschaft", "antidisestablishmentarianism", "tokenization", "https://example.com/a/b?c=d&e=f",
                     "transformers", "naïveté", "Привет", "世界你好", "😀😀😀", "                ", "\n\n\n\n", "0123456789", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"] {
            words.append(bytes(text))
            words.append(bytes(" " + text))
        }
        // Arbitrary bytes, valid UTF-8 or not, including the ones with no token.
        var random = SplitMix64(seed: seed &+ 99)
        for _ in 0..<2_000 {
            words.append((0..<Int(random.next() % 30) + 1).map { _ in UInt8(truncatingIfNeeded: random.next()) })
        }

        for word in words {
            let ours = try tokenizer.encodeWord(word, missingBytes: .skip)
            #expect(ours == reference.encode(word: word), "word \(word)")
        }
        #expect(words.count > 2_500)
    }

    // MARK: A control token is a barrier

    @Test("SmolLM2: <|endoftext|> cuts two texts apart", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Barrier() throws { try barrier(.smolLM2Q8, seed: 1009) }

    @Test("OLMoE: <|endoftext|> cuts two texts apart", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeBarrier() throws { try barrier(.olmoeQ8, seed: 1010) }

    private func barrier(_ model: PinnedModel, seed: UInt64) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        let separator = "<|endoftext|>"
        let separatorID = try #require(tokenizer.vocabulary.id(forText: separator))
        #expect(tokenizer.vocabulary.types[separatorID] == .control)
        var fuzzer = TextFuzzer(seed: seed)
        var checked = 0
        for round in 0..<Self.rounds {
            let first = fuzzer.text(), second = fuzzer.text()
            if first.containsBytes(of: separator) || second.containsBytes(of: separator) { continue }
            let joined = try tokenizer.encode(first + separator + second, addSpecial: false)
            let apart = try tokenizer.encode(first, addSpecial: false) + [separatorID] + (try tokenizer.encode(second, addSpecial: false))
            #expect(joined == apart, "round \(round): \(first.debugDescription) | \(second.debugDescription)")
            checked += 1
        }
        #expect(checked > Self.rounds / 2)
    }

    // MARK: Random scalars of every plane

    @Test("SmolLM2: random scalars, with unwritable bytes dropped, keep every other byte", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Scalars() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        let missing = LoadedTokenizers.missingBytes(of: tokenizer)
        #expect(missing.count == 21)
        var random = SplitMix64(seed: 1011)
        var dropped = 0
        for round in 0..<(Self.rounds * 2) {
            let text = random.scalarText()
            let expected = bytes(text).filter { !missing.contains($0) }
            dropped += bytes(text).count - expected.count
            for parseSpecial in [true, false] {
                let ids = try tokenizer.encode(text, addSpecial: false, parseSpecial: parseSpecial, missingBytes: .skip)
                #expect(try tokenizer.decodeBytes(ids, renderSpecial: true) == expected, "round \(round): \(text.unicodeScalars.map(\.value))")
            }
            // Without the policy the same text is an error exactly when it has an unwritable byte.
            if expected.count == bytes(text).count {
                #expect(throws: Never.self) { try tokenizer.encode(text, addSpecial: false) }
            } else {
                #expect(throws: TokenizerError.self) { try tokenizer.encode(text, addSpecial: false) }
            }
        }
        #expect(dropped > 0, "no unwritable byte occurred; the policy was not exercised")
    }

    @Test("OLMoE: random scalars of every plane round-trip exactly, with no policy needed", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeScalars() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.olmoeQ8)
        var random = SplitMix64(seed: 1012)
        for round in 0..<(Self.rounds * 2) {
            let text = random.scalarText()
            for parseSpecial in [true, false] {
                let ids = try tokenizer.encode(text, addSpecial: false, parseSpecial: parseSpecial)
                #expect(try tokenizer.decodeBytes(ids, renderSpecial: true) == bytes(text), "round \(round): \(text.unicodeScalars.map(\.value))")
                #expect(try tokenizer.decode(ids, renderSpecial: true).unicodeScalars.map(\.value) == text.unicodeScalars.map(\.value))
            }
        }
    }

    // MARK: Long inputs

    struct LongText: CustomTestStringConvertible {
        let name: String
        let text: String
        var testDescription: String { name }
    }

    static let longTexts: [LongText] = [
        LongText(name: "prose", text: String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 5_000)),
        LongText(name: "100000 spaces", text: String(repeating: " ", count: 100_000)),
        LongText(name: "50000 newlines", text: String(repeating: "\n", count: 50_000)),
        LongText(name: "50000 digits", text: String(repeating: "1234567890", count: 5_000)),
        LongText(name: "20000 emoji", text: String(repeating: "😀", count: 20_000)),
        LongText(name: "CJK", text: String(repeating: "日本語のテキスト", count: 10_000)),
        LongText(name: "one word of 100000 letters", text: String(repeating: "a", count: 100_000)),
        LongText(name: "alternating script", text: String(repeating: "aé日😀 ", count: 10_000)),
    ]

    @Test("SmolLM2: very long texts finish and round-trip", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)),
          .timeLimit(.minutes(2)), arguments: longTexts)
    func smolLM2Long(_ example: LongText) throws { try long(.smolLM2Q8, example) }

    @Test("OLMoE: very long texts finish and round-trip", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)),
          .timeLimit(.minutes(2)), arguments: longTexts)
    func olmoeLong(_ example: LongText) throws { try long(.olmoeQ8, example) }

    private func long(_ model: PinnedModel, _ example: LongText) throws {
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        let ids = try tokenizer.encode(example.text, addSpecial: false)
        #expect(try tokenizer.decodeBytes(ids, renderSpecial: true) == bytes(example.text))
        #expect(ids.count <= example.text.utf8.count)
        #expect(!ids.isEmpty)
    }

    @Test("SmolLM2 gives one token per digit however many there are", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2DigitsAreSingleTokens() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        #expect(try tokenizer.encode(String(repeating: "1234567890", count: 5_000), addSpecial: false).count == 50_000)
    }

    @Test("OLMoE writes 100,000 spaces as 4,166 tokens of 24 spaces and one of 16 (longest added token first)",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeSpaceRuns() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.olmoeQ8)
        let ids = try tokenizer.encode(String(repeating: " ", count: 100_000), addSpecial: false)
        #expect(ids.count == 4_167)
        #expect(ids.prefix(4_166).allSatisfy { $0 == 50254 })            // 24 spaces
        #expect(tokenizer.vocabulary.texts[ids[4_166]] == String(repeating: " ", count: 16))
    }
}
