// Special tokens in the text: "<|im_start|>" must become one token, not a run of punctuation and letters.
//
// Course: not in P037 (its fixture has BOS and EOS added by policy and no added-token matching).
//
// Before pre-tokenization the text is searched for the literal texts of the "special" tokens, longest first; each
// occurrence becomes its token ID and the text between occurrences is tokenized normally. This mirrors llama.cpp's
// `tokenizer_st_partition` (llama-vocab.cpp, commit 1579b0254) in every detail the two target models can reach:
//
//   Which tokens are searched for. Those of type unknown (2), control (3) and user-defined (4).
//   The order. Longest text first, so that a long token wins over a shorter one it contains. (llama.cpp sorts with
//     std::sort, which is unspecified for equal lengths; here ties go to the lower ID. Two different tokens of equal
//     length can only compete if they overlap in the text, which the two target vocabularies do not allow.)
//   Matching. Exact bytes, first occurrence first, occurrences do not overlap, and text that became a token is not
//     searched again by the shorter tokens.
//   `parseSpecial: false`. Skips control and unknown tokens, **but still matches user-defined ones**. This is how
//     llama.cpp follows Hugging Face's tokenizers: an "added token" that is not marked special is always split off.
//     For OLMoE this matters in practice: its user-defined tokens are runs of spaces (so "a" followed by eight spaces
//     is one token for the spaces, whatever `parseSpecial` says) and a few "|||...|||" markers.
//
// Not implemented: llama.cpp's per-token lstrip and rstrip attributes. It sets them only for a few unrelated model
// families (Phi-3, the Jina/Nomic/ModernBERT mask tokens), never for the two models here.
//
// Chat templates (M6) must keep user text away from control tokens: they call `encode(_, parseSpecial: false)` for the
// message text and insert control tokens by ID. That does not keep user-defined tokens out of user text; see above.

struct SpecialTokenSplitter: Sendable {
    /// One part of the input: a stretch of text still to be tokenized, or a token already found.
    enum Fragment: Equatable, Sendable {
        /// A range of the input's UTF-8 bytes.
        case text(Range<Int>)
        case token(Int)
    }

    /// The candidates, longest text first.
    private let candidates: [(id: Int, bytes: [UInt8], type: TokenType)]

    init(vocabulary: Vocabulary) {
        candidates = vocabulary.types.indices
            .filter { vocabulary.types[$0].isMatchedInText }
            .sorted { a, b in
                let lengthA = vocabulary.textBytes[a].count, lengthB = vocabulary.textBytes[b].count
                return lengthA != lengthB ? lengthA > lengthB : a < b
            }
            .map { (id: $0, bytes: vocabulary.textBytes[$0], type: vocabulary.types[$0]) }
    }

    /// The ids of the tokens that are searched for when `parseSpecial` is true, longest text first.
    var searchedIDs: [Int] { candidates.map(\.id) }

    func partition(_ bytes: [UInt8], parseSpecial: Bool) -> [Fragment] {
        var fragments: [Fragment] = bytes.isEmpty ? [] : [.text(0..<bytes.count)]
        for candidate in candidates {
            if !parseSpecial && (candidate.type == .control || candidate.type == .unknown) { continue }
            var next: [Fragment] = []
            next.reserveCapacity(fragments.count)
            for fragment in fragments {
                guard case .text(let range) = fragment else {
                    next.append(fragment)
                    continue
                }
                var start = range.lowerBound
                while let match = Self.find(candidate.bytes, in: bytes, from: start, to: range.upperBound) {
                    if match > start { next.append(.text(start..<match)) }
                    next.append(.token(candidate.id))
                    start = match + candidate.bytes.count
                }
                if start < range.upperBound { next.append(.text(start..<range.upperBound)) }
            }
            fragments = next
        }
        return fragments
    }

    /// The first position in `from..<to` where `pattern` occurs completely inside that range.
    private static func find(_ pattern: [UInt8], in bytes: [UInt8], from: Int, to: Int) -> Int? {
        let length = pattern.count
        guard length > 0, to - from >= length, let first = pattern.first else { return nil }
        var position = from
        let last = to - length
        while position <= last {
            if bytes[position] == first {
                var matches = true
                var offset = 1
                while offset < length {
                    if bytes[position + offset] != pattern[offset] { matches = false; break }
                    offset += 1
                }
                if matches { return position }
            }
            position += 1
        }
        return nil
    }
}
