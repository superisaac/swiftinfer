// Byte-pair encoding of one word: from its UTF-8 bytes to token IDs.
//
// Course: P037. The rule is the course's: start from one token per byte, then repeatedly merge the adjacent pair with
// the lowest rank (the earliest line in `tokenizer.ggml.merges`), the leftmost one if several pairs share that rank,
// until no adjacent pair has a merge.
//
// The course scans every pair after every merge, which is quadratic in the word length. This file does what llama.cpp
// does instead (llm_tokenizer_bpe_session): keep the symbols in a linked list and the candidate pairs in a priority
// queue ordered by (rank, left position). A merge only creates two new candidates, the pairs with its two neighbours.
// A candidate whose symbols have since been merged is stale and is skipped when it comes out. The result is the same
// as the course's rule; the cost is O(n log n).
//
// Symbols are token IDs, not strings. Every merge line "left right" is resolved to IDs when the file is loaded:
// the IDs of left and right, and the ID of the token whose text is left + right. That resolution is also the check
// the course asks for ("existence of left, right, and result tokens; exact result-byte concatenation").

struct MergeTable: Sendable {
    struct Entry: Sendable {
        /// Lower ranks merge first.
        let rank: Int
        /// The token that replaces the pair.
        let merged: Int
    }

    private let entries: [UInt64: Entry]

    /// The number of distinct pairs. Fewer than the lines in the file if the file lists a pair twice.
    var count: Int { entries.count }

    private static func key(_ left: Int, _ right: Int) -> UInt64 { UInt64(left) << 32 | UInt64(right) }

    func entry(left: Int, right: Int) -> Entry? { entries[Self.key(left, right)] }

    /// `lines` are the strings of `tokenizer.ggml.merges`, best merge first. Each is "left right": two token texts
    /// separated by a space. (The separator is the first space after the first byte, as in llama.cpp.)
    init(lines: [String], vocabulary: Vocabulary) throws {
        var entries: [UInt64: Entry] = [:]
        entries.reserveCapacity(lines.count)
        for (rank, line) in lines.enumerated() {
            func invalid(_ reason: String) -> TokenizerError { .invalidMerge(index: rank, text: line, reason: reason) }
            let bytes = Array(line.utf8)
            guard let space = bytes.dropFirst().firstIndex(of: 0x20) else { throw invalid("has no space between its two parts") }
            let left = Array(bytes[..<space]), right = Array(bytes[(space + 1)...])
            guard !right.isEmpty else { throw invalid("its right part is empty") }
            guard let leftID = vocabulary.id(forBytes: left) else { throw invalid("its left part is not a token") }
            guard let rightID = vocabulary.id(forBytes: right) else { throw invalid("its right part is not a token") }
            guard let merged = vocabulary.id(forBytes: left + right) else { throw invalid("the joined text is not a token") }
            // A pair listed twice keeps its first, lowest rank (llama.cpp: unordered_map::emplace does not overwrite).
            let key = Self.key(leftID, rightID)
            if entries[key] == nil { entries[key] = Entry(rank: rank, merged: merged) }
        }
        self.entries = entries
    }
}

/// What to do with a byte that has no token (the vocabulary lacks the GPT-2 character that stands for it).
///
/// OLMoE's vocabulary lacks only the 13 bytes that cannot occur in UTF-8, so no Swift string meets this. SmolLM2's also
/// lacks six control bytes (0x04, 0x06, 0x13, 0x14, 0x16, 0x1D) and 0xF1, 0xF2 (the first byte of the characters in
/// planes 4 to 11), so a text with U+0004 cannot be written in its tokens.
public enum MissingBytePolicy: Sendable {
    /// Throw `TokenizerError.byteNotInVocabulary`. The default: a dropped byte is a prompt that silently changed.
    case error
    /// Drop the byte, as llama.cpp does. The dropped byte still separates its neighbours: they cannot merge across it.
    case skip
}

struct BytePairEncoder: Sendable {
    let merges: MergeTable
    /// The token of each byte's GPT-2 stand-in, nil where the vocabulary has none.
    let byteTokens: [Int?]
    /// Stands in `ids` for a byte without a token while merging. Negative, so it never matches a merge.
    private static let noToken = -2

    init(vocabulary: Vocabulary, merges: MergeTable) {
        self.merges = merges
        byteTokens = ByteUnicodeMap.utf8ForByte.map { vocabulary.id(forBytes: $0) }
    }

    /// The tokens of one word (a piece cut by the pre-tokenizer; any bytes, in practice valid UTF-8).
    func encode(word: ArraySlice<UInt8>, missingBytes: MissingBytePolicy = .error) throws -> [Int] {
        var ids: [Int] = []
        ids.reserveCapacity(word.count)
        for byte in word {
            if let id = byteTokens[Int(byte)] {
                ids.append(id)
            } else if missingBytes == .error {
                throw TokenizerError.byteNotInVocabulary(byte)
            } else {
                ids.append(Self.noToken)
            }
        }
        let count = ids.count
        guard count > 1 else { return ids.filter { $0 >= 0 } }

        // The linked list over positions of `ids`. Merging writes the result into the left slot and unlinks the right
        // one. `previous` is -1 and `next` is `count` at the ends.
        var previous = Array(-1..<count - 1)
        var next = Array(1...count)
        var queue = MergeQueue()

        func offer(_ left: Int, _ right: Int) {
            guard ids[left] >= 0, ids[right] >= 0, let entry = merges.entry(left: ids[left], right: ids[right]) else { return }
            queue.push(.init(rank: entry.rank, left: left, right: right, leftID: ids[left], rightID: ids[right], merged: entry.merged))
        }

        for left in 0..<count - 1 { offer(left, left + 1) }
        while let candidate = queue.popBest() {
            let left = candidate.left, right = candidate.right
            // Stale: one of the two symbols has been merged with something else since this pair was offered.
            // (A symbol only grows, so an unchanged ID means an unchanged symbol. A removed one is marked -1.)
            guard ids[left] == candidate.leftID, ids[right] == candidate.rightID else { continue }

            ids[left] = candidate.merged
            ids[right] = -1
            next[left] = next[right]
            if next[right] < count { previous[next[right]] = left }
            if previous[left] >= 0 { offer(previous[left], left) }
            if next[left] < count { offer(left, next[left]) }
        }

        var result: [Int] = []
        var position = 0
        while position < count {
            if ids[position] >= 0 { result.append(ids[position]) }        // a skipped byte leaves no token
            position = next[position]
        }
        return result
    }
}

/// A binary min-heap of candidate merges, best first: lowest rank, then leftmost.
private struct MergeQueue {
    struct Candidate {
        let rank: Int
        let left: Int
        let right: Int
        let leftID: Int
        let rightID: Int
        let merged: Int
    }

    private var heap: [Candidate] = []

    private static func isBetter(_ a: Candidate, than b: Candidate) -> Bool {
        a.rank != b.rank ? a.rank < b.rank : a.left < b.left
    }

    mutating func push(_ candidate: Candidate) {
        heap.append(candidate)
        var child = heap.count - 1
        while child > 0 {
            let parent = (child - 1) / 2
            guard Self.isBetter(heap[child], than: heap[parent]) else { break }
            heap.swapAt(child, parent)
            child = parent
        }
    }

    mutating func popBest() -> Candidate? {
        guard let best = heap.first else { return nil }
        let last = heap.removeLast()
        if !heap.isEmpty {
            heap[0] = last
            var parent = 0
            while true {
                let leftChild = 2 * parent + 1, rightChild = leftChild + 1
                var smallest = parent
                if leftChild < heap.count, Self.isBetter(heap[leftChild], than: heap[smallest]) { smallest = leftChild }
                if rightChild < heap.count, Self.isBetter(heap[rightChild], than: heap[smallest]) { smallest = rightChild }
                if smallest == parent { break }
                heap.swapAt(parent, smallest)
                parent = smallest
            }
        }
        return best
    }
}
