// M3 tests, part 6: the real tokenizers, against llama.cpp's own answers.
//
// The golden file (Fixtures/tokenizer-goldens.json) was produced by scripts/gen-tokenizer-goldens.py running
// `llama-tokenize` on 147 texts for each target model, once with special tokens parsed and once without. These tests
// need only that file and the model files (the OLMoE header-only copy is enough: a tokenizer reads metadata alone).
// Without a model file the test for that model is skipped with a visible message, never silently passed.
//
// Pass rule (plan section 8, layer 3): the IDs are identical to llama.cpp's, and decode(encode(text)) == text.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · golden vectors from llama.cpp")
struct TokenizerGoldenTests {
    @Test("the golden file is intact, names its oracle, and covers the categories the plan asks for")
    func goldenFile() throws {
        let goldens = try TokenizerGoldens.load()
        #expect(goldens.oracle.contains("1579b0254"), "the oracle must be named: \(goldens.oracle)")
        #expect(goldens.models.keys.sorted() == ["olmoe", "smollm2"])
        for (key, model) in goldens.models {
            #expect(model.cases.count >= 40, "\(key): at least 40 strings per model")
            let names = model.cases.map(\.name)
            #expect(Set(names).count == names.count, "\(key): case names are unique")
            // Plan layer 3: ASCII, contractions, digits, leading/trailing/repeated spaces, newlines, tabs, emoji, CJK,
            // accents, special tokens, random Unicode.
            for required in [
                "hello-world", "contractions", "digits", "leading-spaces", "trailing-spaces", "eight-spaces", "newlines", "tabs",
                "emoji-row", "chinese", "latin-accents", "sp-endoftext", "sp-chat-turn", "fuzz-00", "fuzz-59",
            ] {
                #expect(names.contains(required), "\(key): missing the case '\(required)'")
            }
            #expect(model.cases.filter { $0.name.hasPrefix("fuzz-") }.count == 60)
        }
    }

    @Test("SmolLM2: every golden text gives llama.cpp's IDs", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2() throws {
        try verify(model: .smolLM2Q8, key: "smollm2")
    }

    @Test("OLMoE: every golden text gives llama.cpp's IDs", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoe() throws {
        try verify(model: .olmoeQ8, key: "olmoe")
    }

    private func verify(model: PinnedModel, key: String) throws {
        let goldens = try TokenizerGoldens.load()
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        let cases = try #require(goldens.models[key]).cases
        for golden in cases {
            let label = "\(key) '\(golden.name)' \(golden.text.debugDescription)"
            // The goldens were made with --no-bos, so special tokens are not added around the text.
            let parsed = try tokenizer.encode(golden.text, addSpecial: false, parseSpecial: true)
            let literal = try tokenizer.encode(golden.text, addSpecial: false, parseSpecial: false)
            #expect(parsed == golden.ids, "\(label), parseSpecial: true")
            #expect(literal == golden.idsNoParse, "\(label), parseSpecial: false")
            // Round trip: with special tokens rendered, decoding gives the text back, in both modes.
            // Compared as bytes: String == is canonical equivalence, which would hide a changed scalar sequence.
            #expect(try tokenizer.decodeBytes(parsed, renderSpecial: true) == Array(golden.text.utf8), "\(label): round trip, parsed")
            #expect(try tokenizer.decodeBytes(literal, renderSpecial: true) == Array(golden.text.utf8), "\(label): round trip, literal")
        }
    }

    // MARK: The goldens say what they should

    private func golden(_ model: String, _ name: String) throws -> TokenizerGoldens.Case {
        let cases = try #require(try TokenizerGoldens.load().models[model]).cases
        return try #require(cases.first { $0.name == name }, "no case '\(name)' for \(model)")
    }

    @Test("the two models cut digits differently, and the goldens show it: SmolLM2 one token per digit, OLMoE fewer")
    func digitsDiffer() throws {
        #expect(try golden("smollm2", "digits").ids.count == 10)
        #expect(try golden("olmoe", "digits").ids.count < 10)
    }

    @Test("OLMoE: a run of eight spaces is one token whether or not special tokens are parsed")
    func olmoeSpaceRunsAreAddedTokens() throws {
        let eightSpaces = try golden("olmoe", "eight-spaces")
        #expect(eightSpaces.ids == eightSpaces.idsNoParse)          // user-defined tokens match either way
        #expect(eightSpaces.ids.count == 3)                         // a, the eight-space token, b
    }

    @Test("a control token is one ID when parsed and several when not (OLMoE <|endoftext|>, SmolLM2 <|im_end|>)")
    func controlTokensDependOnTheFlag() throws {
        let olmo = try golden("olmoe", "sp-endoftext")
        #expect(olmo.ids == [50279])
        #expect(olmo.idsNoParse.count > 1)
        let smol = try golden("smollm2", "sp-adjacent")
        #expect(smol.ids == [1, 2, 1])
        #expect(smol.idsNoParse.count > 3)
    }
}

@Suite("M3 · the real vocabularies")
struct TokenizerRealVocabularyTests {
    /// The bytes that cannot occur in UTF-8 text.
    static let neverInUTF8: Set<Int> = Set([0xC0, 0xC1]).union(0xF5...0xFF)

    @Test("SmolLM2: 49,152 tokens, 17 control tokens, the smollm pre-tokenizer, BOS <|im_start|> and EOS <|im_end|>",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Facts() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        let vocabulary = tokenizer.vocabulary
        #expect(tokenizer.preTokenizer == .smollm)
        #expect(vocabulary.count == 49_152)
        #expect(tokenizer.mergeCount == 48_900)
        #expect(vocabulary.types.filter { $0 == .control }.count == 17)
        #expect(vocabulary.types.filter { $0 == .normal }.count == 49_152 - 17)
        #expect(vocabulary.bosID == 1 && vocabulary.texts[1] == "<|im_start|>")
        #expect(vocabulary.eosID == 2 && vocabulary.texts[2] == "<|im_end|>")
        #expect(!vocabulary.addBOS && !vocabulary.addEOS)
        // The 17 control tokens are IDs 0...16 and are the whole special list.
        #expect(Set(tokenizer.specialTokenIDs) == Set(0...16))
        // Known IDs, from llama-tokenize: "Hello" is 19556 and " world" ('Ġworld') is 905.
        #expect(vocabulary.id(forText: "Hello") == 19556)
        #expect(vocabulary.id(forText: "\u{120}world") == 905)
        #expect(vocabulary.id(forText: "\u{120}") == 216)
    }

    @Test("OLMoE: 50,304 tokens; 3 control, 26 user-defined (23 space runs and 3 markers), 23 unused; BOS = EOS = <|endoftext|>",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeFacts() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.olmoeQ8)
        let vocabulary = tokenizer.vocabulary
        #expect(tokenizer.preTokenizer == .olmo)
        #expect(vocabulary.count == 50_304)
        #expect(tokenizer.mergeCount == 50_009)
        #expect(vocabulary.types.filter { $0 == .control }.count == 3)
        #expect(vocabulary.types.filter { $0 == .userDefined }.count == 26)
        #expect(vocabulary.types.filter { $0 == .unused }.count == 23)
        #expect(vocabulary.types.filter { $0 == .normal }.count == 50_304 - 3 - 26 - 23)
        #expect(vocabulary.bosID == 50279 && vocabulary.eosID == 50279 && vocabulary.texts[50279] == "<|endoftext|>")
        #expect(!vocabulary.addBOS && !vocabulary.addEOS)
        // The 23 user-defined space runs: 24 spaces at ID 50254 down to 2 spaces at 50276.
        for (offset, id) in (50254...50276).enumerated() {
            #expect(vocabulary.types[id] == .userDefined)
            #expect(vocabulary.texts[id] == String(repeating: " ", count: 24 - offset), "ID \(id)")
        }
        // ...and three markers: |||IP_ADDRESS||| is ID 0, the other two are 50277 and 50278.
        #expect(vocabulary.texts[0] == "|||IP_ADDRESS|||" && vocabulary.types[0] == .userDefined)
        #expect(vocabulary.texts[50277] == "|||EMAIL_ADDRESS|||" && vocabulary.texts[50278] == "|||PHONE_NUMBER|||")
        #expect(vocabulary.types[1] == .control && vocabulary.texts[1] == "<|padding|>")
        #expect(vocabulary.types[50280] == .control && vocabulary.texts[50280] == "<pad>")
        #expect(tokenizer.specialTokenIDs.count == 29)
        #expect(vocabulary.id(forText: "Hello") == 12092)
        #expect(vocabulary.id(forText: "\u{120}world") == 1533)
    }

    @Test("SmolLM2 has no token for 21 bytes: the 13 that cannot occur in UTF-8, six control bytes, and F1 and F2",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2MissingBytes() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        #expect(missingBytes(of: tokenizer) == Self.neverInUTF8.union([0x04, 0x06, 0x13, 0x14, 0x16, 0x1D, 0xF1, 0xF2]).sorted())
    }

    @Test("OLMoE has no token for exactly the 13 bytes that cannot occur in UTF-8, so every Swift string can be encoded",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeMissingBytes() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.olmoeQ8)
        #expect(missingBytes(of: tokenizer) == Self.neverInUTF8.sorted())
        // Spot check what that promises: no error for any scalar class.
        for text in ["\u{0}\u{4}\u{1D}", "\u{10FFFF}\u{40000}\u{80000}", "😀日本語é\u{1}\u{7F}"] {
            #expect(throws: Never.self) { try tokenizer.encode(text) }
        }
    }

    @Test("SmolLM2 reports an unwritable byte by default, and drops it (as llama.cpp does) when told to",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2MissingByteBehaviour() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        #expect(throws: TokenizerError.byteNotInVocabulary(0x04)) { try tokenizer.encode("a\u{4}b") }
        // llama-tokenize gives [81, 82] for the same text (checked when this test was written).
        #expect(try tokenizer.encode("a\u{4}b", missingBytes: .skip) == [81, 82])
        // U+40000 starts with F1, which has no token; the other three bytes (80 80 80) are written.
        #expect(throws: TokenizerError.byteNotInVocabulary(0xF1)) { try tokenizer.encode("\u{40000}") }
    }

    @Test("SmolLM2: every normal token is written in byte stand-ins, so decoding never meets a character it cannot map",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2NormalTokensUseStandIns() throws { try normalTokensUseStandIns(.smolLM2Q8) }

    @Test("OLMoE: every normal token is written in byte stand-ins, so decoding never meets a character it cannot map",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeNormalTokensUseStandIns() throws { try normalTokensUseStandIns(.olmoeQ8) }

    private func normalTokensUseStandIns(_ model: PinnedModel) throws {
        let vocabulary = try LoadedTokenizers.tokenizer(model).vocabulary
        var offenders: [Int] = []
        for id in vocabulary.texts.indices where vocabulary.types[id] == .normal {
            if vocabulary.texts[id].unicodeScalars.contains(where: { ByteUnicodeMap.byte(forScalar: $0.value) == nil }) {
                offenders.append(id)
            }
        }
        #expect(offenders.isEmpty, "normal tokens with a character that is not a byte stand-in: \(offenders.prefix(10))")
    }

    @Test("SmolLM2: no duplicate merge pair, and every merge result is a token (the loader checks it)",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2MergesAreConsistent() throws { try mergesAreConsistent(.smolLM2Q8) }

    @Test("OLMoE: no duplicate merge pair, and every merge result is a token (the loader checks it)",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeMergesAreConsistent() throws { try mergesAreConsistent(.olmoeQ8) }

    private func mergesAreConsistent(_ model: PinnedModel) throws {
        let url = try #require(ModelFiles.url(for: model))
        let lines = try Vocabulary.strings(try GGUFFile(path: url.path), "tokenizer.ggml.merges")
        let tokenizer = try LoadedTokenizers.tokenizer(model)
        #expect(tokenizer.mergeCount == lines.count)
        #expect(Set(lines).count == lines.count)
    }

    private func missingBytes(of tokenizer: Tokenizer) -> [Int] {
        (0..<256).filter { tokenizer.vocabulary.id(forBytes: ByteUnicodeMap.utf8ForByte[$0]) == nil }
    }
}
