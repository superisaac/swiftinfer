// The pre-tokenizer: cut the text into "words" before BPE sees it. BPE never merges across a cut.
//
// Course: P037 lists this as a limitation ("production tokenizers may apply regex pretokenization before BPE").
// For a real checkpoint it is part of the model's input protocol: the same merges applied to differently cut words
// give different token IDs.
//
// The GGUF key `tokenizer.ggml.pre` names the cutting rule. The two models of this project use:
//
//   "olmo"    one expression, GPT-2's:
//               's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
//   "smollm"  two expressions applied one after the other: first  \p{N}  (every number scalar becomes its own word,
//             so digits are never merged), then GPT-2's expression on each resulting piece.
//
// Both lists are what llama.cpp's `llm_tokenizer_bpe` uses for these names (llama-vocab.cpp, `case
// LLAMA_VOCAB_PRE_TYPE_SMOLLM` and `_OLMO`, commit 1579b0254). Note that llama.cpp's GPT-2 expression has no trailing
// `|\s+` (the textbook one does); the scanner below follows llama.cpp, because that is what the reference does.
//
// Why a hand-written scanner and not NSRegularExpression: the expressions are matched by scalar class, and the class
// rules must be exactly llama.cpp's. Foundation's regex engine (ICU) has its own idea of \s and \p{L}, and no way to
// say "this piece ends here". The scanner is about 70 lines and every branch quotes the part of the expression it
// implements. llama.cpp does the same for this expression (`unicode_regex_split_custom_gpt2`).
//
// Everything works on Unicode scalars, never on Swift `Character`s. A Character is a grapheme cluster ("e" plus a
// combining accent, a flag, a family emoji); the expressions know nothing about clusters. For example the accent in
// "é" written as e + U+0301 is not a letter (category Mn), so the expression cuts between the e and the accent.

public enum PreTokenizer: String, CaseIterable, Sendable {
    case olmo
    case smollm

    /// The value of `tokenizer.ggml.pre` that selects this pre-tokenizer.
    public var ggufName: String { rawValue }

    public init?(ggufName: String) { self.init(rawValue: ggufName) }

    /// The expressions of this pre-tokenizer, applied in order; each one re-cuts every piece the previous one made.
    enum Stage: Sendable {
        /// `\p{N}`: each number scalar is a word of its own; the text between them stays in pieces.
        case isolateNumbers
        /// GPT-2's expression (see the top of this file).
        case gpt2
    }

    var stages: [Stage] {
        switch self {
        case .olmo: return [.gpt2]
        case .smollm: return [.isolateNumbers, .gpt2]
        }
    }

    /// Cuts `scalars` into words: consecutive ranges that cover every index exactly once. Empty input gives no words.
    func split(_ scalars: [Unicode.Scalar]) -> [Range<Int>] {
        guard !scalars.isEmpty else { return [] }
        var pieces = [0..<scalars.count]
        for stage in stages {
            var next: [Range<Int>] = []
            next.reserveCapacity(pieces.count)
            for piece in pieces {
                switch stage {
                case .isolateNumbers: Self.isolateNumbers(scalars, in: piece, into: &next)
                case .gpt2: Self.splitGPT2(scalars, in: piece, into: &next)
                }
            }
            pieces = next
        }
        return pieces
    }

    // MARK: Scalar classes

    /// The four classes the expressions tell apart.
    enum ScalarClass: Equatable, Sendable {
        case letter       // \p{L}: Lu, Ll, Lt, Lm, Lo
        case number       // \p{N}: Nd, Nl, No
        case whitespace   // \s: the Unicode White_Space property
        case other        // everything else: punctuation, symbols, marks, controls, unassigned scalars
    }

    /// The class of a scalar, from the Unicode data of this Swift's standard library.
    ///
    /// llama.cpp takes the same facts from a table it generated (scripts/gen-unicode-data.py, from UnicodeData.txt):
    /// category L* is a letter, N* a number, and a fixed list (the White_Space property) is whitespace. The two agree
    /// unless the table and this Swift ship different Unicode versions; the test target measures that.
    ///
    /// Whitespace is the White_Space property, not "isspace": U+001C to U+001F are not whitespace here (C's and
    /// Python's isspace say they are), and U+0085 and U+00A0 are.
    static func classify(_ scalar: Unicode.Scalar) -> ScalarClass {
        if scalar.value < 128 { return asciiClasses[Int(scalar.value)] }
        return classifyByProperties(scalar)
    }

    static func classifyByProperties(_ scalar: Unicode.Scalar) -> ScalarClass {
        if scalar.properties.isWhitespace { return .whitespace }
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return .letter
        case .decimalNumber, .letterNumber, .otherNumber:
            return .number
        default:
            return .other
        }
    }

    /// The Unicode version of this Swift's standard library: the newest "age" of any scalar. (Swift has no direct query.)
    /// The classes above come from that data, so a text with characters newer than the data llama.cpp's table was made
    /// from can be cut differently (see the guide, "Unicode versions"). Computed once, in about 50 ms.
    public static let unicodeVersion: (major: Int, minor: Int) = {
        var newest = (major: 0, minor: 0)
        for value in UInt32(0)...0x10FFFF {
            guard let scalar = Unicode.Scalar(value), let age = scalar.properties.age else { continue }
            if (age.major, age.minor) > (newest.major, newest.minor) { newest = (age.major, age.minor) }
        }
        return newest
    }()

    /// The classes of the 128 ASCII scalars, computed once from the general rule so that the fast path cannot drift.
    private static let asciiClasses: [ScalarClass] = (0..<128).map { classifyByProperties(Unicode.Scalar(UInt8($0))) }

    // MARK: Expression 1: \p{N}

    private static func isolateNumbers(_ scalars: [Unicode.Scalar], in piece: Range<Int>, into out: inout [Range<Int>]) {
        var start = piece.lowerBound
        for index in piece where classify(scalars[index]) == .number {
            if index > start { out.append(start..<index) }
            out.append(index..<index + 1)
            start = index + 1
        }
        if start < piece.upperBound { out.append(start..<piece.upperBound) }
    }

    // MARK: Expression 2: GPT-2's

    /// Cuts one piece by
    ///
    ///     's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
    ///
    /// At each position the alternatives are tried in this order and the first that matches wins (regex alternation).
    /// The edges of the piece behave like the end of the text: nothing exists beyond them, which matters for the last
    /// alternative, `\s+(?!\S)`: "whitespace that is not followed by a non-space".
    private static func splitGPT2(_ scalars: [Unicode.Scalar], in piece: Range<Int>, into out: inout [Range<Int>]) {
        let end = piece.upperBound
        var position = piece.lowerBound

        // The class at `index`; nil past the end of the piece.
        func scalarClass(_ index: Int) -> ScalarClass? { index < end ? classify(scalars[index]) : nil }

        while position < end {
            let scalar = scalars[position]

            // 's|'t|'m|'d: an apostrophe and one more scalar. 're|'ve|'ll: an apostrophe and two. Lower case only.
            if scalar == "'" && position + 1 < end {
                let first = scalars[position + 1]
                if first == "s" || first == "t" || first == "m" || first == "d" {
                    out.append(position..<position + 2)
                    position += 2
                    continue
                }
                if position + 2 < end {
                    let second = scalars[position + 2]
                    if (first == "r" && second == "e") || (first == "v" && second == "e") || (first == "l" && second == "l") {
                        out.append(position..<position + 3)
                        position += 3
                        continue
                    }
                }
            }

            // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: one optional ASCII space, then a run of scalars of one class.
            // (A space followed by whitespace, or by nothing, has no such run and falls through to the last rules.)
            let hasSpace = scalar == " "
            if let runClass = scalarClass(hasSpace ? position + 1 : position), runClass != .whitespace {
                var runEnd = hasSpace ? position + 1 : position
                while scalarClass(runEnd) == runClass { runEnd += 1 }
                out.append(position..<runEnd)
                position = runEnd
                continue
            }

            // `\s+(?!\S)` then `\s+`. Take the whole whitespace run. If something follows it, the run must not end in
            // front of a non-space, so the regex gives back its last scalar (it starts the next word, usually with a
            // space in front of a letter). A run that reaches the end of the piece is taken whole.
            var runEnd = position
            while scalarClass(runEnd) == .whitespace { runEnd += 1 }
            let length = runEnd - position
            if length > 1 && runEnd < end {
                out.append(position..<runEnd - 1)
                position = runEnd - 1
            } else if length > 0 {
                out.append(position..<runEnd)
                position = runEnd
            } else {
                // Unreachable: every scalar is a letter, a number, whitespace or other. (llama.cpp also emits one.)
                out.append(position..<position + 1)
                position += 1
            }
        }
    }
}
