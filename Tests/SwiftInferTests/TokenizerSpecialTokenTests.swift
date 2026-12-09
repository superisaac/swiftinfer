// M3 tests, part 4: special tokens in the text.
//
// The rules are llama.cpp's (see SpecialTokenSplitter.swift), and each test pins one of them with a vocabulary built
// to expose it. The rule that is easiest to get wrong, and the one that matters for OLMoE: `parseSpecial: false`
// switches off control and unknown tokens only. User-defined tokens are still matched, because the reference follows
// Hugging Face's "added tokens": text that equals one is split off before the pre-tokenizer sees it. (The golden vectors
// confirm this on the real OLMoE file: eight spaces are one token whatever the flag says.)

import Foundation
import Testing
@testable import SwiftInfer

/// The 256 byte tokens (ID = byte), then special-looking tokens of every type, in the order below.
enum SpecialVocabulary {
    static let a = 256          // control      "<a>"
    static let ab = 257         // control      "<a><b>"   (contains "<a>" and "<b>")
    static let b = 258          // control      "<b>"
    static let spaces = 259     // user-defined two spaces
    static let unknown = 260    // unknown      "<unk>"
    static let normal = 261     // normal       "<n>"      (looks special, is not)
    static let unused = 262     // unused       "<u>"
    static let ss = 263         // user-defined "ss"

    static func tokenizer() throws -> Tokenizer {
        var texts = (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) }
        var types = [TokenType](repeating: .normal, count: 256)
        let extra: [(String, TokenType)] = [
            ("<a>", .control), ("<a><b>", .control), ("<b>", .control), ("  ", .userDefined),
            ("<unk>", .unknown), ("<n>", .normal), ("<u>", .unused), ("ss", .userDefined),
        ]
        for (text, type) in extra {
            texts.append(text)
            types.append(type)
        }
        return try Tokenizer(vocabulary: Vocabulary(texts: texts, types: types), mergeLines: [], preTokenizer: .olmo)
    }

    /// The bytes of ASCII text as tokens: with no merges, each byte is its own token.
    static func bytes(_ text: String) -> [Int] { text.utf8.map(Int.init) }
}

@Suite("M3 · special tokens")
struct TokenizerSpecialTokenTests {
    let tokenizer: Tokenizer
    typealias V = SpecialVocabulary

    init() throws { tokenizer = try SpecialVocabulary.tokenizer() }

    @Test("unknown, control and user-defined tokens are searched for, longest text first; normal and unused ones are not")
    func searchedTokens() {
        // "<a><b>" (6 bytes), "<unk>" (5), then "<a>" and "<b>" (3 each, lower ID first), then "  " and "ss" (2 each).
        #expect(tokenizer.specialTokenIDs == [V.ab, V.unknown, V.a, V.b, V.spaces, V.ss])
    }

    @Test("a longer special token wins over the shorter ones inside it")
    func longestWins() throws {
        #expect(try tokenizer.encode("<a><b>") == [V.ab])
        // The shorter ones still match where the longer does not.
        #expect(try tokenizer.encode("<b><a>") == [V.b, V.a])
        #expect(try tokenizer.encode("<a> <b>") == [V.a, 32, V.b])      // the space between them is the byte token 32
    }

    @Test("text around special tokens is tokenized normally, in order")
    func textBetween() throws {
        #expect(try tokenizer.encode("x<a>y<b>z") == [120, V.a, 121, V.b, 122])
        #expect(try tokenizer.encode("<a>x") == [V.a, 120])
        #expect(try tokenizer.encode("x<a>") == [120, V.a])
        #expect(try tokenizer.encode("<a><a><a>") == [V.a, V.a, V.a])
        #expect(try tokenizer.encode("<a>") == [V.a])
        #expect(try tokenizer.encode("") == [])
    }

    @Test("matches are found left to right and do not overlap")
    func nonOverlapping() throws {
        // "sss": the first two characters are the token, the third is left over.
        #expect(try tokenizer.encode("sss") == [V.ss, 115])
        #expect(try tokenizer.encode("ssss") == [V.ss, V.ss])
        #expect(try tokenizer.encode("sssss") == [V.ss, V.ss, 115])
        // Five spaces: two tokens and one space (the byte token of the space is 32).
        #expect(try tokenizer.encode("     ") == [V.spaces, V.spaces, 32])
    }

    @Test("parseSpecial: false skips control and unknown tokens but still matches user-defined ones")
    func parseSpecialFalse() throws {
        let text = "a<a>  b<unk>"
        #expect(try tokenizer.encode(text, parseSpecial: true) == [97, V.a, V.spaces, 98, V.unknown])
        // <a> and <unk> become ordinary bytes; the two spaces are still one user-defined token.
        #expect(try tokenizer.encode(text, parseSpecial: false) == [97] + V.bytes("<a>") + [V.spaces, 98] + V.bytes("<unk>"))
        #expect(try tokenizer.encode("<a><b>", parseSpecial: false) == V.bytes("<a><b>"))
        #expect(try tokenizer.encode("ss", parseSpecial: false) == [V.ss])
    }

    @Test("a normal or unused token is never matched, even if its text looks special")
    func normalTokensAreText() throws {
        #expect(try tokenizer.encode("<n>") == V.bytes("<n>"))
        #expect(try tokenizer.encode("<u>") == V.bytes("<u>"))
    }

    @Test("matching is by bytes: multi-byte text next to a special token is untouched")
    func multibyteNeighbours() throws {
        #expect(try tokenizer.encode("é<a>é") == [0xC3, 0xA9, V.a, 0xC3, 0xA9])
        #expect(try tokenizer.encode("日<b>本") == [0xE6, 0x97, 0xA5, V.b, 0xE6, 0x9C, 0xAC])
    }

    @Test("the partition lists text ranges and tokens in order")
    func partitionFragments() {
        let splitter = SpecialTokenSplitter(vocabulary: tokenizer.vocabulary)
        let bytes = Array("x<a>yy<b>".utf8)
        #expect(splitter.partition(bytes, parseSpecial: true) == [.text(0..<1), .token(V.a), .text(4..<6), .token(V.b)])
        #expect(splitter.partition(bytes, parseSpecial: false) == [.text(0..<9)])
        #expect(splitter.partition([], parseSpecial: true) == [])
        #expect(splitter.partition(Array("<a><b>".utf8), parseSpecial: true) == [.token(V.ab)])
    }

    @Test("every text round-trips, with or without parsing, when special tokens are rendered")
    func roundTrip() throws {
        let texts = ["", "plain", "x<a>y", "<a><b><a>", "  ", "a  b   c", "ss sss", "<unk><n><u>", "é<a>日<b>🎉"]
        for text in texts {
            for parse in [true, false] {
                let ids = try tokenizer.encode(text, parseSpecial: parse)
                #expect(try tokenizer.decode(ids, renderSpecial: true) == text, "\(text.debugDescription) parse \(parse)")
            }
        }
    }
}
