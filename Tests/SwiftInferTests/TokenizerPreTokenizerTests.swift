// M3 tests, part 2: the pre-tokenizer, which cuts text into words before BPE.
//
// Every expectation below was worked out by hand from the expression, alternative by alternative, before the code was
// run. The expression is GPT-2's:
//
//     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
//
// "olmo" applies it as it is. "smollm" first makes every number scalar a word of its own (`\p{N}`), then applies it to
// each piece; the edge of a piece acts like the end of the text, which changes how whitespace next to a digit is cut.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · pre-tokenizer")
struct TokenizerPreTokenizerTests {
    struct Case: CustomTestStringConvertible {
        let text: String
        let olmo: [String]
        let smollm: [String]
        var testDescription: String { text.debugDescription }
        /// For texts without numbers both pre-tokenizers cut alike.
        init(_ text: String, _ words: [String]) { self.text = text; olmo = words; smollm = words }
        init(_ text: String, olmo: [String], smollm: [String]) { self.text = text; self.olmo = olmo; self.smollm = smollm }
    }

    static let cases: [Case] = [
        // Alternative by alternative
        Case("Hello, world!", ["Hello", ",", " world", "!"]),
        Case("I'm sure it's fine, we've done it", ["I", "'m", " sure", " it", "'s", " fine", ",", " we", "'ve", " done", " it"]),
        Case("they'll see you're right he'd go don't", ["they", "'ll", " see", " you", "'re", " right", " he", "'d", " go", " don", "'t"]),
        // Upper-case contractions are not contractions: the apostrophe starts a run of "other" and the letter stands alone.
        Case("IT'S", ["IT", "'", "S"]),
        Case("rock'n'roll", ["rock", "'", "n", "'", "roll"]),
        // A space in front of an apostrophe belongs to the punctuation run, so " 't" is not a contraction.
        Case("'s 't", ["'s", " '", "t"]),
        // The contraction needs its letters inside the piece: a lone apostrophe at the end is just punctuation.
        Case("it'", ["it", "'"]),
        Case("it're", ["it", "'re"]),
        Case(" !!! ?", [" !!!", " ?"]),
        Case("a !? b", ["a", " !?", " b"]),
        Case("x.y", ["x", ".", "y"]),
        Case("{\"a\": 1}", olmo: ["{\"", "a", "\":", " 1", "}"], smollm: ["{\"", "a", "\":", " ", "1", "}"]),

        // Numbers: runs for OLMo, single scalars for SmolLM
        Case("x1y22z333", olmo: ["x", "1", "y", "22", "z", "333"], smollm: ["x", "1", "y", "2", "2", "z", "3", "3", "3"]),
        Case(" 42", olmo: [" 42"], smollm: [" ", "4", "2"]),
        Case("abc123def", olmo: ["abc", "123", "def"], smollm: ["abc", "1", "2", "3", "def"]),
        Case("3.14", olmo: ["3", ".", "14"], smollm: ["3", ".", "1", "4"]),
        Case("a 1 b", olmo: ["a", " 1", " b"], smollm: ["a", " ", "1", " b"]),
        // Other numerals are numbers too: Arabic-Indic digits (Nd), superscript two and a fraction (No), a Roman numeral (Nl).
        Case("\u{663}\u{664}", olmo: ["\u{663}\u{664}"], smollm: ["\u{663}", "\u{664}"]),
        Case("x\u{B2}", ["x", "\u{B2}"]),
        Case("\u{BD} \u{2167}", olmo: ["\u{BD}", " \u{2167}"], smollm: ["\u{BD}", " ", "\u{2167}"]),

        // Whitespace: `\s+(?!\S)` gives its last scalar to the next word
        Case("a  b", ["a", " ", " b"]),
        Case("a   b", ["a", "  ", " b"]),
        Case("trailing   ", ["trailing", "   "]),
        Case("  x", [" ", " x"]),
        Case(" ", [" "]),
        Case("\n\n\n", ["\n\n\n"]),
        Case("a\n\nb", ["a", "\n", "\n", "b"]),
        Case("a\n\n\nb", ["a", "\n\n", "\n", "b"]),
        Case("a \n b", ["a", " \n", " b"]),
        Case("tab\there", ["tab", "\t", "here"]),
        Case("a\r\nb", ["a", "\r", "\n", "b"]),
        // At the edge of a piece the lookahead sees "end of text": the whole run is one word.
        Case("a   1", olmo: ["a", "  ", " 1"], smollm: ["a", "   ", "1"]),

        // Unicode whitespace is the White_Space property
        Case("a\u{A0}b", ["a", "\u{A0}", "b"]),
        Case("a \u{A0}b", ["a", " ", "\u{A0}", "b"]),
        Case("a\u{2003}b\u{3000}c", ["a", "\u{2003}", "b", "\u{3000}", "c"]),
        Case("a\u{85}b\u{2028}c\u{2029}d", ["a", "\u{85}", "b", "\u{2028}", "c", "\u{2029}", "d"]),
        // ...and nothing else: these are not whitespace, so they are "other" and a run of them is one word.
        Case("a\u{200B}b", ["a", "\u{200B}", "b"]),
        Case("a\u{1C} b", ["a", "\u{1C}", " b"]),
        Case("a\u{FEFF}\u{200D}b", ["a", "\u{FEFF}\u{200D}", "b"]),

        // Scalars, not grapheme clusters: a combining mark is not a letter, so it is cut from its base.
        Case("e\u{301}", ["e", "\u{301}"]),
        Case("caf\u{E9}", ["caf\u{E9}"]),
        Case("\u{939}\u{93F}\u{928}\u{94D}\u{926}\u{940}", ["\u{939}", "\u{93F}", "\u{928}", "\u{94D}", "\u{926}", "\u{940}"]),

        // Letters of every kind: Lu Ll Lt Lm Lo
        Case("Zzǅʰª", ["Zzǅʰª"]),
        Case("你好，世界！", ["你好", "，", "世界", "！"]),
        Case("Hello 世界 123", olmo: ["Hello", " 世界", " 123"], smollm: ["Hello", " 世界", " ", "1", "2", "3"]),

        // Symbols, emoji, sequences: all "other", so one run
        Case("a😀b", ["a", "😀", "b"]),
        Case("😀😀 😀", ["😀😀", " 😀"]),
        Case("👨\u{200D}👩\u{200D}👧", ["👨\u{200D}👩\u{200D}👧"]),
        Case("\u{2764}\u{FE0F}", ["\u{2764}\u{FE0F}"]),
        // Private use, a noncharacter and an unassigned scalar are "other" as well.
        Case("\u{E000}\u{FFFF}\u{378}", ["\u{E000}\u{FFFF}\u{378}"]),

        Case("", []),
    ]

    @Test("OLMo: GPT-2's expression", arguments: cases)
    func olmo(_ c: Case) {
        #expect(PreTokenizer.olmo.words(c.text) == c.olmo)
    }

    @Test("SmolLM: numbers alone, then GPT-2's expression", arguments: cases)
    func smollm(_ c: Case) {
        #expect(PreTokenizer.smollm.words(c.text) == c.smollm)
    }

    @Test("the words tile the text: concatenated they give it back, with no empty word")
    func wordsTileTheText() {
        var fuzzer = TextFuzzer(seed: 3)
        for _ in 0..<500 {
            let text = fuzzer.text()
            for pre in PreTokenizer.allCases {
                let words = pre.words(text)
                #expect(words.joined() == text, "\(pre) \(text.debugDescription)")
                #expect(!words.contains(""), "\(pre) \(text.debugDescription)")
            }
        }
    }

    @Test("scalar classes: letters, numbers, whitespace and everything else")
    func classes() {
        let letters: [Unicode.Scalar] = ["a", "Z", "\u{E9}", "\u{1C5}" /* Lt */, "\u{2B0}" /* Lm */, "\u{AA}" /* Lo */, "\u{4F60}", "\u{1D4B3}"]
        let numbers: [Unicode.Scalar] = ["0", "9", "\u{663}" /* Nd */, "\u{B2}" /* No */, "\u{BD}", "\u{2167}" /* Nl */]
        let whitespace: [Unicode.Scalar] = [" ", "\t", "\n", "\u{B}", "\u{C}", "\r", "\u{85}", "\u{A0}", "\u{1680}", "\u{2000}", "\u{200A}", "\u{2028}", "\u{2029}", "\u{202F}", "\u{205F}", "\u{3000}"]
        let other: [Unicode.Scalar] = [
            "!", "_", "'", "$", "~", "\u{0}", "\u{1}", "\u{1C}", "\u{1F}", "\u{7F}",
            "\u{301}" /* Mn */, "\u{93F}" /* Mc */, "\u{200B}" /* Cf */, "\u{180E}", "\u{E000}" /* Co */, "\u{FFFF}", "\u{378}" /* Cn */, "\u{1F600}",
        ]
        for scalar in letters { #expect(PreTokenizer.classify(scalar) == .letter, "U+\(String(scalar.value, radix: 16, uppercase: true))") }
        for scalar in numbers { #expect(PreTokenizer.classify(scalar) == .number, "U+\(String(scalar.value, radix: 16, uppercase: true))") }
        for scalar in whitespace { #expect(PreTokenizer.classify(scalar) == .whitespace, "U+\(String(scalar.value, radix: 16, uppercase: true))") }
        for scalar in other { #expect(PreTokenizer.classify(scalar) == .other, "U+\(String(scalar.value, radix: 16, uppercase: true))") }
    }

    @Test("the ASCII table agrees with the general rule for every ASCII scalar")
    func asciiFastPath() {
        for value in 0..<128 {
            let scalar = Unicode.Scalar(UInt8(value))
            #expect(PreTokenizer.classify(scalar) == PreTokenizer.classifyByProperties(scalar), "U+\(value)")
        }
    }

    @Test("pre-tokenizer names: the two supported, nothing else")
    func names() {
        #expect(PreTokenizer(ggufName: "olmo") == .olmo)
        #expect(PreTokenizer(ggufName: "smollm") == .smollm)
        for name in ["", "OLMO", "gpt-2", "default", "llama-bpe", "qwen2"] {
            #expect(PreTokenizer(ggufName: name) == nil, "'\(name)'")
        }
    }
}
