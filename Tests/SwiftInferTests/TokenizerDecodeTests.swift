// M3 tests, part 5: decoding, and the streaming decoder that must never emit half a character.
//
// A token can hold part of a character: the emoji U+1F600 is four bytes and often four tokens. A streaming decoder that
// decoded each token on its own would print four replacement characters. The tests here fix what it holds back and what
// it emits, and a property test compares it with whole-text decoding on random byte sequences, valid and invalid.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · decoding")
struct TokenizerDecodeTests {
    let toy: Tokenizer

    init() throws { toy = try ToyTokenizer.tokenizer() }

    // MARK: Bytes and text

    @Test("decode is the inverse of encode for ordinary text")
    func roundTrip() throws {
        for text in ["", "the", "hello world", "café", "日本語のテキスト", "a  b\n\n c\t", "😀 emoji 🎉", "\u{85}\u{200B}\u{FFFD}", "'s 't"] {
            #expect(try toy.decode(try toy.encode(text)) == text, "\(text.debugDescription)")
            #expect(try toy.decodeBytes(try toy.encode(text)) == Array(text.utf8))
        }
    }

    @Test("a merged token writes the bytes of its parts")
    func mergedTokensWriteTheirBytes() throws {
        #expect(try toy.decodeBytes([259]) == Array("the".utf8))                 // the
        #expect(try toy.decodeBytes([260]) == Array(" the".utf8))                // Ġthe: the space is part of the token
        #expect(try toy.decodeBytes([261]) == [0xC3, 0xA9])                      // é
        #expect(try toy.decode([261]) == "é")
    }

    @Test("token IDs outside the vocabulary are errors")
    func invalidIDs() throws {
        let size = toy.vocabulary.count
        #expect(size == 266)
        for id in [-1, size, size + 1, Int.max, Int.min] {
            #expect(throws: TokenizerError.invalidTokenID(id, vocabularySize: size)) { try toy.decodeBytes([id]) }
        }
        #expect(throws: TokenizerError.self) { try toy.decode([97, 98, 999]) }
        var stream = toy.makeStreamingDecoder()
        #expect(throws: TokenizerError.invalidTokenID(-5, vocabularySize: size)) { try stream.append(-5) }
    }

    @Test("decode is strict: bytes that are not UTF-8 are an error with the offset, decodeBytes keeps them")
    func strictDecode() throws {
        #expect(try toy.decodeBytes([0xFF]) == [0xFF])                           // P037: raw decode preserves [0xff]
        #expect(throws: TokenizerError.invalidUTF8(offset: 0)) { try toy.decode([0xFF]) }
        #expect(throws: TokenizerError.invalidUTF8(offset: 2)) { try toy.decode([104, 105, 0xE2, 0x82]) }   // "hi" and half a euro sign
        #expect(throws: TokenizerError.invalidUTF8(offset: 1)) { try toy.decode([0x61, 0xC0, 0x80]) }      // overlong NUL
        #expect(try toy.decode([0xE2, 0x82, 0xAC]) == "€")
    }

    @Test("control and unknown tokens write nothing unless asked; user-defined ones always write their text")
    func renderingRules() throws {
        let tokenizer = try SpecialVocabulary.tokenizer()
        typealias V = SpecialVocabulary
        #expect(try tokenizer.decode([97, V.a, 98]) == "ab")
        #expect(try tokenizer.decode([97, V.a, 98], renderSpecial: true) == "a<a>b")
        #expect(try tokenizer.decode([V.unknown]) == "")
        #expect(try tokenizer.decode([V.unknown], renderSpecial: true) == "<unk>")
        #expect(try tokenizer.decode([V.spaces, V.ss]) == "  ss")
        #expect(try tokenizer.decode([V.spaces, V.ss], renderSpecial: true) == "  ss")
        // Unused tokens write nothing at all; a normal token writes its bytes.
        #expect(try tokenizer.decode([V.unused], renderSpecial: true) == "")
        #expect(try tokenizer.decode([V.normal]) == "<n>")
    }

    @Test("a normal token with a character that is not a byte stand-in is copied as text (llama.cpp writes [UNK_BYTE...])")
    func nonStandInCharacter() throws {
        let vocabulary = try Vocabulary(texts: (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) } + ["日本"])
        let tokenizer = try Tokenizer(vocabulary: vocabulary, mergeLines: [], preTokenizer: .olmo)
        #expect(try tokenizer.decode([256]) == "日本")
    }

    // MARK: Streaming

    @Test("streaming: ASCII is emitted at once, a split character waits for its last byte")
    func streamingSplitCharacter() throws {
        var stream = toy.makeStreamingDecoder()
        #expect(try stream.append(104) == "h")
        // é is C3 A9: nothing after the first byte, the character after the second.
        #expect(try stream.append(0xC3) == "")
        #expect(stream.pendingByteCount == 1)
        #expect(try stream.append(0xA9) == "é")
        #expect(stream.pendingByteCount == 0)
        // 😀 is F0 9F 98 80.
        #expect(try stream.append(0xF0) == "")
        #expect(try stream.append(0x9F) == "")
        #expect(try stream.append(0x98) == "")
        #expect(stream.pendingByteCount == 3)
        #expect(try stream.append(0x80) == "😀")
        #expect(stream.finish() == "")
    }

    @Test("streaming: one token can end a character, hold a whole one, and start another; only the unfinished part waits")
    func streamingEmitsThePrefix() throws {
        // A token whose bytes are AC 61 C3: the end of €, then 'a', then the first byte of é. (Real vocabularies have
        // such tokens: merges are learned on bytes and know nothing about character boundaries.)
        let spanning = ToyTokenizer.standIns([0xAC, 0x61, 0xC3])
        let vocabulary = try Vocabulary(texts: (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) } + [spanning])
        let tokenizer = try Tokenizer(vocabulary: vocabulary, mergeLines: [], preTokenizer: .olmo)
        var stream = tokenizer.makeStreamingDecoder()
        #expect(try stream.append(0xE2) == "")              // first byte of €
        #expect(try stream.append(0x82) == "")
        #expect(try stream.append(256) == "€a")             // the € is complete, then a; the lead byte of é waits
        #expect(stream.pendingByteCount == 1)
        #expect(try stream.append(0xA9) == "é")
        #expect(stream.finish() == "")
    }

    @Test("streaming: finish flushes an unfinished character as one replacement character")
    func streamingFinish() throws {
        var stream = toy.makeStreamingDecoder()
        #expect(try stream.append(0xF0) == "")
        #expect(try stream.append(0x9F) == "")
        #expect(stream.finish() == "\u{FFFD}")             // F0 9F is one maximal invalid subsequence
        #expect(stream.finish() == "")                       // finish empties the decoder
        // Bytes that can never become valid are replaced at once; they are not held back.
        var other = toy.makeStreamingDecoder()
        #expect(try other.append(0xFF) == "\u{FFFD}")
        #expect(try other.append(0x80) == "\u{FFFD}")
        #expect(other.pendingByteCount == 0)
    }

    @Test("streaming: control tokens write nothing, and nothing is held for them")
    func streamingSpecials() throws {
        let tokenizer = try SpecialVocabulary.tokenizer()
        var stream = tokenizer.makeStreamingDecoder()
        #expect(try stream.append(0xC3) == "")
        #expect(try stream.append(SpecialVocabulary.a) == "")     // writes no bytes: the unfinished é is still waiting
        #expect(try stream.append(0xA9) == "é")
        var rendering = tokenizer.makeStreamingDecoder(renderSpecial: true)
        #expect(try rendering.append(SpecialVocabulary.a) == "<a>")
    }

    @Test("streaming equals whole-text decoding on random bytes, valid and invalid, however the tokens fall")
    func streamingProperty() throws {
        var random = SplitMix64(seed: 41)
        let toyTokens = Array(0..<256)            // in the toy vocabulary, token b is the byte b
        for round in 0..<2000 {
            // A mix of valid UTF-8 (random scalars) and garbage bytes, so that every kind of boundary and error occurs.
            var bytes: [UInt8] = []
            for _ in 0..<Int(random.next() % 24) {
                switch random.next() % 4 {
                case 0: bytes.append(UInt8(truncatingIfNeeded: random.next()))
                case 1: bytes.append(contentsOf: Array(String(Unicode.Scalar(UInt8(random.next() % 128))).utf8))
                default:
                    let planes: [ClosedRange<UInt32>] = [0x80...0x7FF, 0x800...0xD7FF, 0xE000...0xFFFF, 0x10000...0x10FFFF]
                    let plane = planes[Int(random.next() % 4)]
                    let scalar = Unicode.Scalar(plane.lowerBound + UInt32(random.next() % UInt64(plane.count)))!
                    bytes.append(contentsOf: Array(String(scalar).utf8))
                }
            }
            var stream = toy.makeStreamingDecoder()
            var streamed = ""
            for byte in bytes { streamed += try stream.append(toyTokens[Int(byte)]) }
            streamed += stream.finish()
            #expect(streamed == String(decoding: bytes, as: UTF8.self), "round \(round): \(bytes)")
        }
    }

    // MARK: The UTF-8 boundary rule

    struct TailCase: CustomTestStringConvertible {
        let bytes: [UInt8]
        let held: Int
        init(_ bytes: [UInt8], _ held: Int) { self.bytes = bytes; self.held = held }
        var testDescription: String { bytes.map { String(format: "%02X", $0) }.joined(separator: " ") + " holds \(held)" }
    }

    static let tailCases: [TailCase] = [
        TailCase([], 0), TailCase([0x41], 0), TailCase([0x80], 0),
        TailCase([0xC3], 1), TailCase([0xC3, 0xA9], 0), TailCase([0xC3, 0xA9, 0xC3], 1), TailCase([0xC2, 0x41], 0),
        TailCase([0xE2], 1), TailCase([0xE2, 0x82], 2), TailCase([0xE2, 0x82, 0xAC], 0), TailCase([0xE2, 0x82, 0xAC, 0xE2], 1),
        TailCase([0xE2, 0x41], 0),
        TailCase([0xF0], 1), TailCase([0xF0, 0x9F], 2), TailCase([0xF0, 0x9F, 0x98], 3), TailCase([0xF0, 0x9F, 0x98, 0x80], 0),
        TailCase([0xF0, 0x9F, 0x41], 0),
        // Second bytes that no valid character can have: not held back, because they will never be completed.
        TailCase([0xE0, 0x80], 0), TailCase([0xE0, 0xA0], 2), TailCase([0xED, 0xA0], 0), TailCase([0xED, 0x9F], 2),
        TailCase([0xF0, 0x80], 0), TailCase([0xF0, 0x90], 2), TailCase([0xF4, 0x90], 0), TailCase([0xF4, 0x8F], 2),
        // Bytes that cannot start a character.
        TailCase([0xC0], 0), TailCase([0xC1], 0), TailCase([0xF5], 0), TailCase([0xFF], 0), TailCase([0xC0, 0x80], 0),
    ]

    @Test("how many trailing bytes could still be completed into a character", arguments: tailCases)
    func incompleteTail(_ example: TailCase) {
        #expect(UTF8Boundary.incompleteTailLength(of: example.bytes) == example.held)
    }

    @Test("the first invalid offset")
    func firstInvalidOffset() {
        #expect(UTF8Boundary.firstInvalidOffset(in: []) == 0)
        #expect(UTF8Boundary.firstInvalidOffset(in: Array("héllo".utf8)) == 6)
        #expect(UTF8Boundary.firstInvalidOffset(in: [0x68, 0xE2, 0x82]) == 1)
        #expect(UTF8Boundary.firstInvalidOffset(in: [0xFF]) == 0)
        #expect(UTF8Boundary.firstInvalidOffset(in: [0x61, 0x62, 0xC0, 0x80]) == 2)
    }
}
