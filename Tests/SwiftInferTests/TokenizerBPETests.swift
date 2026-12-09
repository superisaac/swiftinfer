// M3 tests, part 3: byte-pair encoding, against the course's own fixture (P037) and against a reference.
//
// The fixture is P037's: IDs 0...255 are the bytes, 256 is BOS, 257 is EOS, and 258...265 are the eight merges
//   th the Ġthe é ll ell hell hello    (ranks 0 to 7)
// written here in GPT-2's form (the space is Ġ, é is the two stand-ins Ã and ©). The numbers in the tests are the
// course's, taken from its README, not computed by this code.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · byte-pair encoding")
struct TokenizerBPETests {
    let toy: Tokenizer
    let reference: ReferenceBPE

    init() throws {
        toy = try ToyTokenizer.tokenizer()
        reference = ReferenceBPE(texts: ToyTokenizer.texts, mergeLines: ToyTokenizer.mergeLines)
    }

    // MARK: P037's worked examples

    @Test("P037: 'the the' merges th, then the, then ' the', in rank order")
    func courseWorkedSequence() throws {
        // The course's states, one per merge (its README, "Worked merge sequence").
        let courseStates: [[Int]] = [
            [258, 101, 32, 116, 104, 101],
            [258, 101, 32, 258, 101],
            [259, 32, 258, 101],
            [259, 32, 259],
            [259, 260],
        ]
        // The reference applies the rule one merge at a time; its states must be the course's.
        var states: [[Int]] = []
        let ids = reference.encode(word: Array("the the".utf8)) { symbols in
            states.append(symbols.map { toy.vocabulary.id(forText: $0)! })
        }
        #expect(states == courseStates)
        #expect(ids == [259, 260])
        // The library, which keeps a queue instead of rescanning, gets there too.
        #expect(try toy.encode("the the") == [259, 260])
        // The bytes it started from, in the course's IDs (a byte is its own ID).
        #expect(Array("the the".utf8).map(Int.init) == [116, 104, 101, 32, 116, 104, 101])
    }

    @Test("P037: 'café' merges the two bytes of é and nothing else")
    func courseUnicode() throws {
        #expect(Array("café".utf8).map(Int.init) == [99, 97, 102, 195, 169])
        #expect(try toy.encode("café") == [99, 97, 102, 261])
    }

    @Test("'hello' becomes one token through four merges: ll, ell, hell, hello")
    func hello() throws {
        var states: [[String]] = []
        _ = reference.encode(word: Array("hello".utf8)) { states.append($0) }
        #expect(states == [["h", "e", "ll", "o"], ["h", "ell", "o"], ["hell", "o"], ["hello"]])
        #expect(try toy.encode("hello") == [265])
    }

    @Test("P037: the leftmost of equal pairs merges first ('lll' is ll then l, not l then ll)")
    func leftmostTie() throws {
        #expect(try toy.encode("lll") == [262, 108])
        #expect(try toy.encode("llll") == [262, 262])
        #expect(try toy.encode("lllll") == [262, 262, 108])
    }

    @Test("a word with no merge keeps one token per byte")
    func noMerges() throws {
        #expect(try toy.encode("xyz") == [120, 121, 122])
        #expect(try toy.encode("日") == [0xE6, 0x97, 0xA5])   // three bytes, three tokens
    }

    // MARK: Cutting the text into words by byte offsets

    /// The first and last scalar of each UTF-8 length, the edges of the surrogate gap, and the largest scalar.
    static let edgeScalars: [UInt32] = [0x0, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF]

    @Test("the first and last scalar of each UTF-8 length keep their bytes: alone, inside a word, and after a special token",
          arguments: PreTokenizer.allCases)
    func boundaryScalars(_ pre: PreTokenizer) throws {
        // No merge applies to these scalars, so a text must give exactly its UTF-8 bytes, one token per byte.
        let tokenizer = try ToyTokenizer.tokenizer(preTokenizer: pre)
        func bytes(_ text: String) -> [Int] { text.utf8.map(Int.init) }
        for value in Self.edgeScalars {
            let scalar = String(Unicode.Scalar(value)!)
            let label = "U+" + String(value, radix: 16, uppercase: true)
            for text in [scalar, "a" + scalar + "b", " " + scalar, scalar + "  ", "1" + scalar + "2"] {
                #expect(try tokenizer.encode(text, addSpecial: false) == bytes(text), "\(label) in \(text.debugDescription)")
            }
            // After a special token the text is a slice of the input that does not start at byte 0.
            #expect(
                try tokenizer.encode("<s>" + scalar + "</s>" + scalar, addSpecial: false)
                    == [ToyTokenizer.bos] + bytes(scalar) + [ToyTokenizer.eos] + bytes(scalar),
                "\(label) after special tokens")
        }
    }

    @Test("the byte length counted for each of the 1,112,064 Unicode scalars is the length of its UTF-8 form")
    func byteOffsetOfEveryScalar() {
        var text = String.UnicodeScalarView()
        for value in UInt32(0)...0x10FFFF {
            if let scalar = Unicode.Scalar(value) { text.append(scalar) }      // the 2,048 surrogates are not scalars
        }
        let bytes = Array(String(text).utf8)
        let (scalars, offsets) = Tokenizer.scalarsAndOffsets(of: bytes[...])
        #expect(scalars.count == 0x110000 - 0x800)
        #expect(offsets.count == scalars.count + 1)
        #expect(offsets.first == 0 && offsets.last == bytes.count)
        let wrong = scalars.indices.filter { offsets[$0 + 1] - offsets[$0] != String(scalars[$0]).utf8.count }
        #expect(wrong.isEmpty, "first scalars with a wrong length: \(wrong.prefix(3).map { "U+" + String(scalars[$0].value, radix: 16, uppercase: true) })")
    }

    // MARK: Rank is checkpoint data

    @Test("P037: swapping two merges' ranks changes the tokens but not the bytes")
    func rankIntervention() throws {
        let texts = (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) } + ["ab", "bc"]
        let vocabulary = try Vocabulary(texts: texts)
        let abFirst = try Tokenizer(vocabulary: vocabulary, mergeLines: ["a b", "b c"], preTokenizer: .olmo)
        let bcFirst = try Tokenizer(vocabulary: vocabulary, mergeLines: ["b c", "a b"], preTokenizer: .olmo)
        let ab = try abFirst.encode("abc")
        let bc = try bcFirst.encode("abc")
        #expect(ab == [256, 99])        // ab, c
        #expect(bc == [97, 257])        // a, bc
        #expect(try abFirst.decode(ab) == "abc")
        #expect(try bcFirst.decode(bc) == "abc")
    }

    @Test("a pair listed twice keeps its first rank (llama.cpp does not overwrite)")
    func duplicateMergeKeepsFirstRank() throws {
        let texts = (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) } + ["th", "he"]
        let vocabulary = try Vocabulary(texts: texts)
        // t+h is listed first and again last. With the first rank (0) it beats h+e (1); with the last (2) it would lose.
        let tokenizer = try Tokenizer(vocabulary: vocabulary, mergeLines: ["t h", "h e", "t h"], preTokenizer: .olmo)
        #expect(tokenizer.mergeCount == 2)
        #expect(try tokenizer.encode("the") == [256, 101])      // th, e
    }

    // MARK: The library against the reference

    @Test("the queue-based encoder equals the rescanning reference on random words of the toy vocabulary")
    func toyAgainstReference() throws {
        var random = SplitMix64(seed: 37)
        // Raw bytes, not text: the letters of the merges, a space, x, and the two bytes of é (which may or may not meet).
        let alphabet: [UInt8] = Array("thelo x".utf8) + [0xC3, 0xA9]
        let vocabulary = try ToyTokenizer.vocabulary()
        let encoder = BytePairEncoder(vocabulary: vocabulary, merges: try MergeTable(lines: ToyTokenizer.mergeLines, vocabulary: vocabulary))
        for _ in 0..<3000 {
            let length = Int(random.next() % 40) + 1
            let word = (0..<length).map { _ in alphabet[Int(random.next() % UInt64(alphabet.count))] }
            #expect(try encoder.encode(word: word[...]) == reference.encode(word: word), "\(word)")
        }
    }

    // MARK: Policy: BOS and EOS (P037's special-token policy matrix)

    struct Policy: CustomTestStringConvertible {
        let bos: Bool
        let eos: Bool
        var testDescription: String { "BOS \(bos ? "on" : "off"), EOS \(eos ? "on" : "off")" }
    }

    @Test("empty and nonempty text under all four BOS/EOS policies",
          arguments: [Policy(bos: false, eos: false), Policy(bos: true, eos: false), Policy(bos: false, eos: true), Policy(bos: true, eos: true)])
    func specialTokenPolicy(_ policy: Policy) throws {
        let tokenizer = try ToyTokenizer.tokenizer(addBOS: policy.bos, addEOS: policy.eos)
        let bos = policy.bos ? [ToyTokenizer.bos] : []
        let eos = policy.eos ? [ToyTokenizer.eos] : []
        #expect(try tokenizer.encode("") == bos + eos)
        #expect(try tokenizer.encode("the") == bos + [259] + eos)
        // Specials are added outside the merged text, and only when asked for.
        #expect(try tokenizer.encode("the", addSpecial: false) == [259])
        #expect(try tokenizer.encode("", addSpecial: false) == [])
    }

    // MARK: Loading checks (P037: "existence of left, right, and result tokens; exact result-byte concatenation")

    @Test("a merge must name tokens that exist, and its result must be the concatenation")
    func mergeValidation() throws {
        let vocabulary = try ToyTokenizer.vocabulary()
        func failure(_ lines: [String]) -> TokenizerError? {
            do { _ = try Tokenizer(vocabulary: vocabulary, mergeLines: lines, preTokenizer: .olmo); return nil } catch { return error as? TokenizerError }
        }
        // The left part is not a token ("xy" is not in the toy vocabulary)
        #expect(failure(["xy z"]) == .invalidMerge(index: 0, text: "xy z", reason: "its left part is not a token"))
        #expect(failure(["x yz"]) == .invalidMerge(index: 0, text: "x yz", reason: "its right part is not a token"))
        // Both parts exist, but "x" + "y" is not a token
        #expect(failure(["t h", "x y"]) == .invalidMerge(index: 1, text: "x y", reason: "the joined text is not a token"))
        #expect(failure(["th"]) == .invalidMerge(index: 0, text: "th", reason: "has no space between its two parts"))
        #expect(failure(["t "]) == .invalidMerge(index: 0, text: "t ", reason: "its right part is empty"))
        #expect(failure([""]) == .invalidMerge(index: 0, text: "", reason: "has no space between its two parts"))
        #expect(failure(["t h", "th e"]) == nil)
        #expect(failure([]) == nil)
    }

    @Test("the separator is the first space after the first byte")
    func mergeSeparator() throws {
        // llama.cpp looks for the separator from the second byte on. In GPT-2 form a space never occurs in a token, so
        // this only decides which error a malformed line gets, and the exact error shows which rule was applied.
        let vocabulary = try ToyTokenizer.vocabulary()
        func failure(_ line: String) -> TokenizerError? {
            do { _ = try MergeTable(lines: [line], vocabulary: vocabulary); return nil } catch { return error as? TokenizerError }
        }
        // The only space is the first byte, which is not searched, so there is no separator.
        #expect(failure(" th") == .invalidMerge(index: 0, text: " th", reason: "has no space between its two parts"))
        // The first space splits "t h e" into "t" and "h e", and "h e" is not a token. (The last space would give "t h".)
        #expect(failure("t h e") == .invalidMerge(index: 0, text: "t h e", reason: "its right part is not a token"))
    }

    // MARK: Missing bytes

    @Test("a byte without a token is an error by default, and is dropped as a barrier with .skip")
    func missingByte() throws {
        // A vocabulary with the base bytes except 'b' (0x62), and a merge of "a" + "c"... which can never join across the gap.
        var texts = (0..<256).map { String(ToyTokenizer.standIn(UInt8($0))) } + ["ac"]
        texts[0x62] = "[no b]"
        let tokenizer = try Tokenizer(vocabulary: Vocabulary(texts: texts), mergeLines: ["a c"], preTokenizer: .olmo)
        #expect(try tokenizer.encode("ac") == [256])
        #expect(throws: TokenizerError.byteNotInVocabulary(0x62)) { try tokenizer.encode("abc") }
        // "b" is a letter, so "abc" is one word. Dropping b early would let a and c merge into "ac"; they must not.
        #expect(try tokenizer.encode("abc", missingBytes: .skip) == [97, 99])
        #expect(try tokenizer.encode("b", missingBytes: .skip) == [])
        #expect(try tokenizer.encode("bbb", missingBytes: .skip) == [])
    }

    // MARK: Long words

    @Test("a very long word stays fast: the merge loop is O(n log n)")
    func longWord() throws {
        let text = String(repeating: "l", count: 200_000)
        let ids = try toy.encode(text)
        #expect(ids == [Int](repeating: 262, count: 100_000))
    }
}
