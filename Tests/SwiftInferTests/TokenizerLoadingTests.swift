// M3 tests, part 7: loading a tokenizer from a GGUF file's metadata.
//
// The tokenizer is part of the checkpoint (P037): a file that says it uses some other tokenizer family, an unknown
// pre-tokenizer, a merge that names a token that is not there, or two tokens with one text, is refused with a message
// that names the problem. Each test builds a small GGUF file in memory with one fault and expects that one error.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · loading a tokenizer from GGUF")
struct TokenizerLoadingTests {
    /// The toy tokenizer's metadata with `change` applied, parsed as a GGUF file.
    func load(_ change: (inout [MetadataEntry]) -> Void = { _ in }) throws -> Tokenizer {
        var entries = ToyTokenizer.metadata()
        change(&entries)
        var builder = GGUFBuilder()
        builder.metadata = entries
        return try Tokenizer(file: try TestFiles.parse(builder.build()))
    }

    func failure(_ change: (inout [MetadataEntry]) -> Void) -> TokenizerError? {
        do { _ = try load(change); return nil } catch { return error as? TokenizerError }
    }

    func replace(_ key: String, with value: GGUFValue, in entries: inout [MetadataEntry]) {
        entries.removeAll { $0.keyName == key }
        entries.append(.value(key, value))
    }

    // MARK: A good file

    @Test("a file with the toy vocabulary loads and tokenizes like the hand-built toy")
    func loadsTheToy() throws {
        let tokenizer = try load()
        #expect(tokenizer.vocabulary.count == 266)
        #expect(tokenizer.mergeCount == 8)
        #expect(tokenizer.preTokenizer == .olmo)
        #expect(tokenizer.vocabulary.bosID == 256 && tokenizer.vocabulary.eosID == 257)
        #expect(!tokenizer.vocabulary.addBOS && !tokenizer.vocabulary.addEOS)
        #expect(try tokenizer.encode("the the") == [259, 260])
        #expect(try tokenizer.encode("café") == [99, 97, 102, 261])
        #expect(tokenizer.vocabulary.types[256] == .control && tokenizer.vocabulary.types[0] == .normal)
    }

    @Test("both supported pre-tokenizer names load")
    func preTokenizerNames() throws {
        for pre in PreTokenizer.allCases {
            let tokenizer = try load { replace("tokenizer.ggml.pre", with: .string(pre.ggufName), in: &$0) }
            #expect(tokenizer.preTokenizer == pre)
        }
    }

    @Test("add_bos_token and add_eos_token come from the file, and default to false")
    func bosPolicyFromTheFile() throws {
        let withBOS = try load { replace("tokenizer.ggml.add_bos_token", with: .bool(true), in: &$0) }
        #expect(withBOS.vocabulary.addBOS && !withBOS.vocabulary.addEOS)
        #expect(try withBOS.encode("the") == [256, 259])
        #expect(try withBOS.encode("the", addSpecial: false) == [259])
        let both = try load {
            replace("tokenizer.ggml.add_bos_token", with: .bool(true), in: &$0)
            replace("tokenizer.ggml.add_eos_token", with: .bool(true), in: &$0)
        }
        #expect(try both.encode("") == [256, 257])
        #expect(try load().encode("the") == [259])
    }

    // MARK: Faults

    @Test("no tokenizer.ggml.model")
    func missingModel() {
        #expect(failure { $0.removeAll { $0.keyName == "tokenizer.ggml.model" } } == .missingKey("tokenizer.ggml.model"))
    }

    @Test("a tokenizer family other than byte-level BPE is refused by name", arguments: ["llama", "bert", "t5", "rwkv", "GPT2", ""])
    func unsupportedModel(_ model: String) {
        #expect(failure { replace("tokenizer.ggml.model", with: .string(model), in: &$0) } == .unsupportedModel(model))
    }

    @Test("tokenizer.ggml.model must be a string")
    func modelWrongType() {
        #expect(failure { replace("tokenizer.ggml.model", with: .uint32(1), in: &$0) } == .wrongType(key: "tokenizer.ggml.model", expected: "a string"))
    }

    @Test("a missing or unknown pre-tokenizer is refused, with the supported names in the message")
    func preTokenizerFaults() {
        #expect(failure { $0.removeAll { $0.keyName == "tokenizer.ggml.pre" } } == .unsupportedPreTokenizer(nil))
        #expect(failure { replace("tokenizer.ggml.pre", with: .string("gpt-4o"), in: &$0) } == .unsupportedPreTokenizer("gpt-4o"))
        #expect(failure { replace("tokenizer.ggml.pre", with: .uint32(3), in: &$0) } == .wrongType(key: "tokenizer.ggml.pre", expected: "a string"))
        let message = TokenizerError.unsupportedPreTokenizer("gpt-4o").description
        #expect(message.contains("gpt-4o") && message.contains("olmo") && message.contains("smollm"))
        #expect(TokenizerError.unsupportedPreTokenizer(nil).description.contains("tokenizer.ggml.pre"))
    }

    @Test("missing or mistyped tokens and merges")
    func tokenAndMergeKeys() {
        #expect(failure { $0.removeAll { $0.keyName == "tokenizer.ggml.tokens" } } == .missingKey("tokenizer.ggml.tokens"))
        #expect(failure { $0.removeAll { $0.keyName == "tokenizer.ggml.merges" } } == .missingKey("tokenizer.ggml.merges"))
        #expect(failure { replace("tokenizer.ggml.tokens", with: .string("x"), in: &$0) } == .wrongType(key: "tokenizer.ggml.tokens", expected: "an array"))
        #expect(failure { replace("tokenizer.ggml.tokens", with: .array(element: .int32, values: [.int32(1)]), in: &$0) }
            == .wrongType(key: "tokenizer.ggml.tokens", expected: "an array of strings"))
        #expect(failure { replace("tokenizer.ggml.token_type", with: .array(element: .string, values: [.string("1")]), in: &$0) }
            == .wrongType(key: "tokenizer.ggml.token_type", expected: "an array of integers"))
        #expect(failure { replace("tokenizer.ggml.bos_token_id", with: .string("1"), in: &$0) }
            == .wrongType(key: "tokenizer.ggml.bos_token_id", expected: "an integer"))
        #expect(failure { replace("tokenizer.ggml.add_bos_token", with: .uint32(1), in: &$0) }
            == .wrongType(key: "tokenizer.ggml.add_bos_token", expected: "a boolean"))
    }

    @Test("token types: fewer than tokens is an error, more is ignored, absent means all normal")
    func tokenTypes() throws {
        let short = (0..<265).map { _ in GGUFValue.int32(1) }
        #expect(failure { replace("tokenizer.ggml.token_type", with: .array(element: .int32, values: short), in: &$0) }
            == .tokenTypesTooShort(types: 265, tokens: 266))
        let long = (0..<300).map { _ in GGUFValue.int32(1) }
        let tokenizer = try load { replace("tokenizer.ggml.token_type", with: .array(element: .int32, values: long), in: &$0) }
        #expect(tokenizer.vocabulary.types.count == 266 && tokenizer.specialTokenIDs.isEmpty)
        // Without types every token is normal, so "<s>" is not matched in the text.
        let untyped = try load { $0.removeAll { $0.keyName == "tokenizer.ggml.token_type" } }
        #expect(untyped.vocabulary.types.allSatisfy { $0 == .normal } && untyped.specialTokenIDs.isEmpty)
        #expect(try untyped.encode("<s>") == "<s>".utf8.map(Int.init))
        // A type outside 0...6 is "undefined" and writes nothing when decoded.
        var odd = [GGUFValue](repeating: .int32(1), count: 266)
        odd[97] = .int32(99)
        let strange = try load { replace("tokenizer.ggml.token_type", with: .array(element: .int32, values: odd), in: &$0) }
        #expect(strange.vocabulary.types[97] == .undefined)
        #expect(try strange.decode([97, 98]) == "b")
    }

    @Test("two tokens with the same text are refused, naming both IDs")
    func duplicateTokens() {
        var texts = ToyTokenizer.texts
        texts[265] = "th"                                           // the toy's ID 258 is also "th"
        let error = failure {
            replace("tokenizer.ggml.tokens", with: .array(element: .string, values: texts.map { .string($0) }), in: &$0)
        }
        #expect(error == .duplicateToken(text: "th", first: 258, second: 265))
        #expect(error?.description.contains("258") == true)
    }

    @Test("an empty token text is renamed [EMPTY_<id>] and keeps its ID, as in llama.cpp")
    func emptyToken() throws {
        var texts = ToyTokenizer.texts
        texts[200] = ""                                             // the stand-in of byte 200
        let tokenizer = try load { replace("tokenizer.ggml.tokens", with: .array(element: .string, values: texts.map { .string($0) }), in: &$0) }
        #expect(tokenizer.vocabulary.texts[200] == "[EMPTY_200]")
        #expect(tokenizer.vocabulary.count == 266)
    }

    @Test("BOS and EOS IDs must be inside the vocabulary, and BOS must exist if it is to be added")
    func specialIDs() {
        #expect(failure { replace("tokenizer.ggml.bos_token_id", with: .uint32(266), in: &$0) }
            == .specialTokenOutOfRange(key: "tokenizer.ggml.bos_token_id", id: 266, vocabularySize: 266))
        #expect(failure { replace("tokenizer.ggml.eos_token_id", with: .int32(-1), in: &$0) }
            == .specialTokenOutOfRange(key: "tokenizer.ggml.eos_token_id", id: -1, vocabularySize: 266))
        #expect(failure {
            $0.removeAll { $0.keyName == "tokenizer.ggml.bos_token_id" }
            replace("tokenizer.ggml.add_bos_token", with: .bool(true), in: &$0)
        } == .missingKey("tokenizer.ggml.bos_token_id"))
        // Without add_bos_token a missing BOS is fine (the target models define one anyway).
        #expect(failure { $0.removeAll { $0.keyName == "tokenizer.ggml.bos_token_id" } } == nil)
    }

    @Test("a bad merge line in the file is reported with its index and text")
    func badMergeInFile() {
        let error = failure { replace("tokenizer.ggml.merges", with: .array(element: .string, values: ["t h", "no-space"].map { .string($0) }), in: &$0) }
        #expect(error == .invalidMerge(index: 1, text: "no-space", reason: "has no space between its two parts"))
        #expect(error?.description.contains("merge 1") == true)
    }

    @Test("every error names what is wrong: each message contains the values it was built from")
    func descriptions() {
        let cases: [(TokenizerError, [String])] = [
            (.missingKey("tokenizer.ggml.merges"), ["tokenizer.ggml.merges"]),
            (.wrongType(key: "k", expected: "a string"), ["'k'", "a string"]),
            (.unsupportedModel("llama"), ["'llama'", "gpt2"]),
            (.unsupportedPreTokenizer("x"), ["'x'", "olmo", "smollm"]),
            (.unsupportedPreTokenizer(nil), ["tokenizer.ggml.pre", "olmo", "smollm"]),
            (.tokenTypesTooShort(types: 1, tokens: 2), ["1 entries", "2 tokens"]),
            (.duplicateToken(text: "ab", first: 11, second: 22), ["11", "22", "'ab'"]),
            (.invalidMerge(index: 3, text: "a b", reason: "why"), ["merge 3", "'a b'", "why"]),
            (.specialTokenOutOfRange(key: "k", id: 9, vocabularySize: 3), ["'k'", "9", "3 tokens"]),
            (.invalidTokenID(7, vocabularySize: 3), ["7", "3 tokens"]),
            (.byteNotInVocabulary(0x04), ["0x04"]),
            (.byteNotInVocabulary(0x1D), ["0x1D"]),
            (.invalidUTF8(offset: 5), ["offset 5"]),
        ]
        for (error, mentions) in cases {
            let message = error.description
            for part in mentions { #expect(message.contains(part), "'\(message)' should contain '\(part)'") }
        }
    }
}
