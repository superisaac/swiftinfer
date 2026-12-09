// M3 tests, part 9: the real tokenizers against llama.cpp itself, live.
//
// The golden file holds llama-tokenize's answers for 147 fixed texts. These tests ask the real thing again, on texts the
// golden file does not have. They need the `llama-tokenize` binary (brew install llama.cpp) and the model files, and are
// skipped with a message without them.
//
//   live         a few hundred seeded random texts per model, the special-token corner cases with parsing on and off,
//                and the very long texts, a handful of oracle calls in all (a few seconds)
//   sweep        every Unicode scalar, in five templates, for each model. Opt-in (SWIFTINFER_EXHAUSTIVE=1): several minutes.
//
// What a sweep can and cannot see. The pre-tokenizer decides where words end; the merge loop then works inside each word.
// Two classifications of one scalar give different IDs only if some merge crosses the word edge they move, and in a
// byte-level vocabulary such merges are rare for scripts other than Latin. The sweep therefore proves that the IDs agree;
// it is weaker evidence that the classes agree. (The class tables are compared directly in TokenizerUnicodeTests.)

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · against llama-tokenize, live", .enabled(if: LlamaTokenize.isAvailable, LlamaTokenize.hint))
struct TokenizerOracleTests {
    // MARK: The harness itself

    @Test("SmolLM2: the oracle gives the IDs known from the vocabulary", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Harness() throws { try harness(.smolLM2Q8, hello: 19556) }

    @Test("OLMoE: the oracle gives the IDs known from the vocabulary", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeHarness() throws { try harness(.olmoeQ8, hello: 12092) }

    private func harness(_ pinned: PinnedModel, hello: Int) throws {
        let url = try #require(ModelFiles.url(for: pinned))
        #expect(try LlamaTokenize.ids(model: url, input: Array("Hello".utf8)) == [hello])
        #expect(try LlamaTokenize.ids(model: url, input: []) == [])
        // A batch is cut at the separator and nowhere else.
        let batch = try OracleBatch(pinned)
        #expect(try batch.compare(["Hello", "", "Hello", " Hello"]).isEmpty)
        #expect(throws: LlamaTokenize.Failure.self) { try batch.compare(["a<|endoftext|>b"]) }
    }

    // MARK: Random texts

    @Test("SmolLM2: 600 random texts have llama.cpp's IDs", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Random() throws { try random(.smolLM2Q8, seed: 2001) }

    @Test("OLMoE: 600 random texts have llama.cpp's IDs", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeRandom() throws { try random(.olmoeQ8, seed: 2002) }

    /// Half the texts are made of the pieces that exercise the pre-tokenizer, half of random scalars from every plane.
    private func random(_ pinned: PinnedModel, seed: UInt64) throws {
        let batch = try OracleBatch(pinned)
        var fuzzer = TextFuzzer(seed: seed)
        var scalars = SplitMix64(seed: seed &+ 1)
        var mismatches: [OracleBatch.Mismatch] = []
        var checked = 0
        for _ in 0..<3 {
            var units: [String] = []
            while units.count < 200 {
                let text = units.count % 2 == 0 ? fuzzer.text() : scalars.scalarText()
                if !text.containsBytes(of: OracleBatch.separator) { units.append(text) }
            }
            mismatches += try batch.compare(units)
            checked += units.count
        }
        #expect(checked == 600)
        #expect(mismatches.isEmpty, "\(mismatches.count) of \(checked) texts differ; the first: \(mismatches.prefix(3))")
    }

    // MARK: Special tokens, parsing on and off

    private static let specialTexts: [String] = [
        "<|endoftext|>", "x<|endoftext|>y", "<|im_start|>user\nhi<|im_end|>\n", "<|padding|>", "<pad>", "<|endoftext|><|endoftext|>",
        "<|endoftext", "<|im_start|", "|||IP_ADDRESS|||", "a|||EMAIL_ADDRESS|||b", "|||PHONE_NUMBER||| ", "||IP_ADDRESS||",
        "  ", "a" + String(repeating: " ", count: 24) + "b", String(repeating: " ", count: 25), String(repeating: " ", count: 100),
        "\t\t  \n  ", " <|endoftext|> ", "<|im_start|>  <|im_end|>",
    ]

    @Test("SmolLM2: special-token texts agree with parsing on and off", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2Specials() throws { try specials(.smolLM2Q8) }

    @Test("OLMoE: special-token texts agree with parsing on and off", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeSpecials() throws { try specials(.olmoeQ8) }

    private func specials(_ pinned: PinnedModel) throws {
        let url = try #require(ModelFiles.url(for: pinned), ModelFiles.hint(pinned))
        let tokenizer = try LoadedTokenizers.tokenizer(pinned)
        for text in Self.specialTexts {
            for parseSpecial in [true, false] {
                let theirs = try LlamaTokenize.ids(model: url, input: Array(text.utf8), parseSpecial: parseSpecial)
                let ours = try tokenizer.encode(text, addSpecial: false, parseSpecial: parseSpecial, missingBytes: .skip)
                #expect(ours == theirs, "\(text.debugDescription), parseSpecial \(parseSpecial): llama.cpp \(theirs), ours \(ours)")
            }
        }
    }

    // MARK: Characters newer than llama.cpp's table

    /// Scalars that are letters or numbers here but unassigned in llama.cpp's Unicode 15.1 table (see TokenizerUnicodeTests).
    /// The two pre-tokenizers cut a text containing one of them differently; the question is whether the IDs differ.
    static func newerThanTheTable() throws -> [Unicode.Scalar] {
        let table = try LlamaClassFixture.load().table()
        return TokenizerUnicodeTests.scalars.filter { table[Int($0.value)].contains(.undefined) && PreTokenizer.classify($0) != .other }
    }

    /// Where the scalar sits: repeated, next to ASCII letters, digits, symbols, spaces and newlines, next to other scripts.
    static let contexts: [(prefix: String, suffix: String)] = [
        ("", ""), ("", "\u{0}"), ("a", ""), ("", "a"), ("a", "a"), ("1", ""), ("", "1"), ("!", ""), ("", "!"), (" ", ""), ("", " "), ("  ", ""),
        ("\n", ""), ("", "\n"), ("\u{E9}", ""), ("", "\u{E9}"), ("\u{65E5}\u{672C}", ""), ("\u{41F}\u{440}\u{438}\u{432}\u{435}\u{442} ", ""),
        ("12", "34"), ("the ", " fox"),
    ]

    @Test("SmolLM2: characters newer than llama.cpp's table, in many contexts, have llama.cpp's IDs",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)), .timeLimit(.minutes(10)))
    func smolLM2NewCharacters() throws { try newCharacters(.smolLM2Q8, name: "smollm2") }

    @Test("OLMoE: characters newer than llama.cpp's table, in many contexts, have llama.cpp's IDs",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)), .timeLimit(.minutes(10)))
    func olmoeNewCharacters() throws { try newCharacters(.olmoeQ8, name: "olmoe") }

    private func newCharacters(_ pinned: PinnedModel, name: String) throws {
        let batch = try OracleBatch(pinned)
        let newScalars = try Self.newerThanTheTable()
        let scalars = newScalars.map { String($0) }
        let contexts = Self.contexts
        // Each scalar doubled and tripled, and in every context.
        let shapes = contexts.count + 2
        let results = batch.compareInParallel(count: scalars.count * shapes) { index in
            let scalar = scalars[index / shapes]
            switch index % shapes {
            case contexts.count: return scalar + scalar
            case contexts.count + 1: return scalar + scalar + scalar
            case let context: return contexts[context].prefix + scalar + contexts[context].suffix
            }
        }
        let (units, mismatches, failures) = results.snapshot
        print("new characters \(name): \(scalars.count) scalars, \(units) texts, \(mismatches.count) differ, \(failures.count) failed calls")
        #expect(failures.isEmpty, "oracle calls failed: \(failures.prefix(5))")
        #expect(units == scalars.count * shapes)

        // The one known difference (plan: known limitation of the tokenizer; guide: "Unicode versions"). SmolLM2 cuts every
        // number scalar into a word of its own before anything else. A digit newer than llama.cpp's table is a number here
        // and "everything else" there, so after two spaces this library cuts "  " | digit (one word "  ", one token ĠĠ),
        // and llama.cpp cuts " " | " digit (two tokens Ġ, Ġ). OLMoE has no such stage, and no text differs.
        let isolatesNumbers = batch.tokenizer.preTokenizer == .smollm
        let newNumbers = newScalars.filter { PreTokenizer.classify($0) == .number }
        let expected = Set(isolatesNumbers ? newNumbers.map { "  " + String($0) } : [])
        let actual = Set(mismatches.map(\.text))
        #expect(actual == expected, "the texts that differ are not exactly \"two spaces and a new number\": \(actual.subtracting(expected).count) unexpected, \(expected.subtracting(actual).count) missing; first unexpected: \(mismatches.filter { !expected.contains($0.text) }.prefix(5))")
        if !mismatches.isEmpty {
            print("new characters \(name): the \(mismatches.count) differences are all two spaces and a new number, e.g. \(mismatches[0])")
        }
    }

    // MARK: Long texts

    @Test("SmolLM2: the very long texts agree", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)), .timeLimit(.minutes(5)))
    func smolLM2Long() throws { try long(.smolLM2Q8) }

    @Test("OLMoE: the very long texts agree", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)), .timeLimit(.minutes(5)))
    func olmoeLong() throws { try long(.olmoeQ8) }

    private func long(_ pinned: PinnedModel) throws {
        let url = try #require(ModelFiles.url(for: pinned), ModelFiles.hint(pinned))
        let tokenizer = try LoadedTokenizers.tokenizer(pinned)
        for example in TokenizerFuzzTests.longTexts {
            let theirs = try LlamaTokenize.ids(model: url, input: Array(example.text.utf8))
            let ours = try tokenizer.encode(example.text, addSpecial: false, missingBytes: .skip)
            #expect(ours == theirs, "\(example.name): \(ours.count) tokens, llama.cpp \(theirs.count)")
        }
    }
}

// MARK: Every Unicode scalar

@Suite("M3 · every Unicode scalar against llama-tokenize",
       .enabled(if: LlamaTokenize.isAvailable && LlamaTokenize.exhaustiveRequested,
                "needs llama-tokenize and SWIFTINFER_EXHAUSTIVE=1 (the sweeps take minutes)"))
struct TokenizerSweepTests {
    /// Where the scalar sits: by itself; between letters, digits or symbols (so that its class decides whether it joins
    /// them); and after a space (which attaches to a following letter, digit or symbol, but not to a space).
    static let templates: [(name: String, prefix: String, suffix: String)] = [
        ("alone", "", ""), ("letters around", "a", "a"), ("digits around", "1", "1"), ("symbols around", "!", "!"), ("space before", " ", ""),
    ]

    /// Every Unicode scalar: all code points but the surrogates, which are not scalars and cannot be in a Swift String.
    static let scalars: [UInt32] = (0...0x10FFFF).filter { !(0xD800...0xDFFF).contains($0) }.map(UInt32.init)

    /// Scalars per oracle call; five units each. About 4,000 units per call is where llama.cpp is still fast.
    static let scalarsPerCall = 800

    @Test("SmolLM2: all scalars, five templates", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)), .timeLimit(.minutes(40)))
    func smolLM2() throws { try sweep(.smolLM2Q8, name: "smollm2") }

    @Test("OLMoE: all scalars, five templates", .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)), .timeLimit(.minutes(40)))
    func olmoe() throws { try sweep(.olmoeQ8, name: "olmoe") }

    private func sweep(_ pinned: PinnedModel, name: String) throws {
        let batch = try OracleBatch(pinned)
        let started = Date()
        // Text number i is template i % 5 around scalar i / 5.
        let results = batch.compareInParallel(count: Self.scalars.count * Self.templates.count, perCall: Self.scalarsPerCall * Self.templates.count) { index in
            let template = Self.templates[index % Self.templates.count]
            return template.prefix + String(Unicode.Scalar(Self.scalars[index / Self.templates.count])!) + template.suffix
        }
        let (units, mismatches, failures) = results.snapshot
        print("sweep \(name): \(units) texts in \(Int(Date().timeIntervalSince(started))) s, \(mismatches.count) differ, \(failures.count) failed calls")

        if !mismatches.isEmpty {
            // The full list is kept in a file so that it can be studied; the report shows the first few.
            let path = FileManager.default.temporaryDirectory.appendingPathComponent("swiftinfer-sweep-\(name).txt")
            try? mismatches.map(\.description).joined(separator: "\n").write(to: path, atomically: true, encoding: .utf8)
            print("sweep \(name): every difference is listed in \(path.path)")
        }
        #expect(units == Self.scalars.count * Self.templates.count)
        #expect(failures.isEmpty, "oracle calls failed: \(failures.prefix(5))")
        #expect(mismatches.isEmpty, "\(mismatches.count) texts differ; the first: \(mismatches.prefix(8))")
    }
}
