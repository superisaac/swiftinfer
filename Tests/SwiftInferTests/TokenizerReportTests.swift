// M3 tests, part 11: the text of `swiftinfer tokenize`, which the golden vectors and the oracle comparison rely on.
//
// `--ids` must print exactly what `llama-tokenize --ids` prints, so the two can be compared with a diff. The table and the
// `--info` report are for people; the tests pin what they must say, not how the columns are spaced.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · the tokenize command's reports")
struct TokenizerReportTests {
    /// Writes the toy tokenizer as a GGUF file and runs `body` with its path.
    /// `withoutByte`: the token that stands for this byte is renamed, so the vocabulary cannot write the byte.
    func withToyFile<Result>(addBOS: Bool? = nil, withoutByte: UInt8? = nil, _ body: (String) throws -> Result) throws -> Result {
        try TestFiles.withTemporaryDirectory { directory in
            var builder = GGUFBuilder()
            builder.metadata = ToyTokenizer.metadata(addBOS: addBOS)
            if let withoutByte {
                var texts = ToyTokenizer.texts
                texts[Int(withoutByte)] = "<renamed>"
                builder.metadata.removeAll { $0.keyName == "tokenizer.ggml.tokens" }
                builder.metadata.append(.value("tokenizer.ggml.tokens", .array(element: .string, values: texts.map { .string($0) })))
            }
            let url = directory.appendingPathComponent("toy.gguf")
            try Data(builder.build().bytes).write(to: url)
            return try body(url.path)
        }
    }

    // The closures say `throws` because their only `try`s are inside #expect, and Swift does not look there when it
    // decides whether a closure throws.

    // MARK: --ids

    @Test("--ids prints llama-tokenize's list format: brackets, comma and space, a newline")
    func idsFormat() throws {
        var options = TokenizeOptions()
        options.idsOnly = true
        try withToyFile { path throws in
            #expect(try tokenizeReport(path: path, text: "the the", options: options) == "[259, 260]\n")
            #expect(try tokenizeReport(path: path, text: "x", options: options) == "[\(Int(UInt8(ascii: "x")))]\n")
            #expect(try tokenizeReport(path: path, text: "", options: options) == "[]\n")
        }
    }

    @Test("--skip-missing-bytes drops a byte that has no token, as llama.cpp does; without it that is an error")
    func skipMissingBytes() throws {
        try withToyFile(withoutByte: 0x04) { path throws in
            var options = TokenizeOptions()
            options.idsOnly = true
            #expect(throws: TokenizerError.byteNotInVocabulary(0x04)) { try tokenizeReport(path: path, text: "a\u{4}b", options: options) }
            options.skipMissingBytes = true
            #expect(try tokenizeReport(path: path, text: "a\u{4}b", options: options) == "[97, 98]\n")
        }
    }

    @Test("--no-bos and --no-parse-special reach the tokenizer")
    func options() throws {
        try withToyFile(addBOS: true) { path throws in
            var options = TokenizeOptions()
            options.idsOnly = true
            #expect(try tokenizeReport(path: path, text: "the", options: options) == "[256, 259]\n")      // BOS, then "the"
            options.addSpecial = false
            #expect(try tokenizeReport(path: path, text: "the", options: options) == "[259]\n")
            // "<s>" is the toy's BOS token: one ID when parsed, its three characters when not.
            options.addSpecial = false
            #expect(try tokenizeReport(path: path, text: "<s>", options: options) == "[256]\n")
            options.parseSpecial = false
            let literal = "[" + "<s>".utf8.map { String($0) }.joined(separator: ", ") + "]\n"
            #expect(try tokenizeReport(path: path, text: "<s>", options: options) == literal)
        }
    }

    // MARK: The table

    @Test("the table lists each token with its type, its text and what it writes, then the count")
    func table() throws {
        try withToyFile { path throws in
            let report = try tokenizeReport(path: path, text: "the the", options: TokenizeOptions())
            let lines = report.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
            #expect(lines.first?.contains("ID") == true && lines.first?.contains("WRITES") == true)
            #expect(lines.contains { $0.contains("259") && $0.contains("normal") && $0.contains("\"the\"") })
            #expect(lines.contains { $0.contains("260") && $0.contains("\u{120}the") && $0.contains("\" the\"") })     // Ġthe writes " the"
            #expect(report.hasSuffix("2 tokens from 7 bytes\n"))
            #expect(try tokenizeReport(path: path, text: "x", options: TokenizeOptions()).hasSuffix("1 token from 1 byte\n"))
            #expect(try tokenizeReport(path: path, text: "", options: TokenizeOptions()).hasSuffix("0 tokens from 0 bytes\n"))
        }
    }

    @Test("a control token is marked as one, and a token that is part of a character is shown as bytes")
    func tableMarksSpecialAndPartialTokens() throws {
        try withToyFile { path throws in
            let report = try tokenizeReport(path: path, text: "<s>\u{E9}", options: TokenizeOptions())
            #expect(report.contains("control") && report.contains("\"<s>\""))
            // é is C3 A9; in the toy they merge into one token (261), which writes a whole character.
            #expect(report.contains("261") && report.contains("\"\u{E9}\""))
            // A lone byte of a character is shown in hexadecimal: the toy has no merge for the emoji's bytes.
            let emoji = try tokenizeReport(path: path, text: "\u{1F600}", options: TokenizeOptions())
            #expect(emoji.contains("<0xF0>") && emoji.contains("<0x9F>") && emoji.contains("<0x98>") && emoji.contains("<0x80>"))
        }
    }

    // MARK: --info

    @Test("--info says what the file's tokenizer is made of")
    func info() throws {
        try withToyFile { path throws in
            let report = try tokenizerInfoReport(path: path)
            for part in [
                "pre-tokenizer", "olmo", "GPT-2 expression", "266 tokens", "8 distinct pairs", "256 of 256 have a token",
                "BOS / EOS token", "256 '<s>' / 257 '</s>'", "adds BOS / EOS", "no / no", "normal 264, control 2",
                "Unicode data, version",
            ] { #expect(report.contains(part), "missing '\(part)' in:\n\(report)") }
            // The two control tokens are listed as matched in the text, and the report says which are matched when.
            #expect(report.contains("(2)") && report.contains("\"<s>\"") && report.contains("\"</s>\""))
            #expect(report.contains("user-defined ones always"))
        }
        let withBOS = try withToyFile(addBOS: true) { try tokenizerInfoReport(path: $0) }
        #expect(withBOS.contains("yes / no"))
    }

    @Test("the Unicode version it reports is the standard library's: at least 15, and the newest scalar age")
    func unicodeVersion() {
        let version = PreTokenizer.unicodeVersion
        #expect(version.major >= 15)
        // 'a' is as old as Unicode 1.1, and no scalar can be newer than the newest one.
        #expect(Unicode.Scalar("a").properties.age.map { ($0.major, $0.minor) <= (version.major, version.minor) } == true)
    }

    @Test("a missing or non-gpt2 tokenizer is a TokenizerError, not a crash", arguments: ["llama", "bert"])
    func reportsPropagateErrors(_ model: String) throws {
        try TestFiles.withTemporaryDirectory { directory in
            var builder = GGUFBuilder()
            builder.metadata = ToyTokenizer.metadata(model: model)
            let url = directory.appendingPathComponent("other.gguf")
            try Data(builder.build().bytes).write(to: url)
            #expect(throws: TokenizerError.unsupportedModel(model)) { try tokenizerInfoReport(path: url.path) }
            #expect(throws: TokenizerError.unsupportedModel(model)) { try tokenizeReport(path: url.path, text: "x", options: TokenizeOptions()) }
        }
    }

    // MARK: The real thing

    @Test("on SmolLM2 the --ids text equals the golden vectors, line for line", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func idsMatchGoldens() throws {
        let url = try #require(ModelFiles.url(for: .smolLM2Q8))
        let golden = try #require(try TokenizerGoldens.load().models["smollm2"]).cases.first { $0.name == "hello-world" }
        let hello = try #require(golden)
        var options = TokenizeOptions()
        options.idsOnly = true
        options.addSpecial = false
        let expected = "[" + hello.ids.map(String.init).joined(separator: ", ") + "]\n"
        #expect(try tokenizeReport(path: url.path, text: hello.text, options: options) == expected)
    }

    @Test("on SmolLM2 --info lists the 21 missing bytes and the 17 control tokens", .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func realInfo() throws {
        let url = try #require(ModelFiles.url(for: .smolLM2Q8))
        let report = try tokenizerInfoReport(path: url.path)
        for part in ["smollm", "each number alone", "49,152 tokens", "48,900 distinct pairs", "235 of 256 have a token", "0x04", "0xF1", "0xFF", "(17)", "\"<|im_end|>\""] {
            #expect(report.contains(part), "missing '\(part)'")
        }
    }
}
