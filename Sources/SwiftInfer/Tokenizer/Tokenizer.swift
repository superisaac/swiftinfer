// The tokenizer: text to token IDs and back, as the model's checkpoint defines it.
//
// Course: P037. Plan section 7.3.
//
//   encode(text):
//     1. split out special tokens ("<|im_start|>" and friends)       SpecialTokenSplitter
//     2. cut the remaining text into words                           PreTokenizer
//     3. write each word's UTF-8 bytes as one token per byte, then merge pairs by rank   BytePairEncoder
//
//   decode(ids): the inverse (Detokenizer.swift).
//
// Everything that decides the IDs comes from the GGUF file: the vocabulary and its token types, the merge list, the
// name of the pre-tokenizer, the BOS and EOS policy. A tokenizer that matches the model must be loaded from that
// model's own file (P037: "tokenizer data is part of checkpoint compatibility").

public struct Tokenizer: Sendable {
    public let vocabulary: Vocabulary
    public let preTokenizer: PreTokenizer
    /// The number of distinct merge pairs.
    public var mergeCount: Int { encoder.merges.count }
    /// The tokens that are matched literally in the input (types unknown, control, user-defined), longest text first.
    public var specialTokenIDs: [Int] { specials.searchedIDs }

    private let encoder: BytePairEncoder
    private let specials: SpecialTokenSplitter

    /// Loads the tokenizer a GGUF file describes. Throws `TokenizerError` if the file's tokenizer is not a byte-level
    /// BPE with one of the supported pre-tokenizers.
    public init(file: GGUFFile) throws {
        guard let model = file["tokenizer.ggml.model"] else { throw TokenizerError.missingKey("tokenizer.ggml.model") }
        guard let modelName = model.string else {
            throw TokenizerError.wrongType(key: "tokenizer.ggml.model", expected: "a string")
        }
        guard modelName == "gpt2" else { throw TokenizerError.unsupportedModel(modelName) }
        guard let pre = file["tokenizer.ggml.pre"] else { throw TokenizerError.unsupportedPreTokenizer(nil) }
        guard let preName = pre.string else {
            throw TokenizerError.wrongType(key: "tokenizer.ggml.pre", expected: "a string")
        }
        guard let preTokenizer = PreTokenizer(ggufName: preName) else { throw TokenizerError.unsupportedPreTokenizer(preName) }
        try self.init(
            vocabulary: try Vocabulary(file: file),
            mergeLines: try Vocabulary.strings(file, "tokenizer.ggml.merges"),
            preTokenizer: preTokenizer)
    }

    init(vocabulary: Vocabulary, mergeLines: [String], preTokenizer: PreTokenizer) throws {
        self.vocabulary = vocabulary
        self.preTokenizer = preTokenizer
        encoder = BytePairEncoder(vocabulary: vocabulary, merges: try MergeTable(lines: mergeLines, vocabulary: vocabulary))
        specials = SpecialTokenSplitter(vocabulary: vocabulary)
    }

    /// The token IDs of `text`.
    ///
    /// - Parameters:
    ///   - addSpecial: Put the BOS token first and the EOS token last, if the model's file asks for them
    ///     (`add_bos_token`, `add_eos_token`; neither of the target models does). The empty text gives `[]` unless a
    ///     token is added.
    ///   - parseSpecial: Recognize the texts of control tokens ("<|im_end|>") as those tokens. With false they are
    ///     tokenized like any other text. User-defined tokens are recognized either way (see SpecialTokenSplitter).
    ///   - missingBytes: What to do with a byte the vocabulary has no token for (see `MissingBytePolicy`).
    public func encode(
        _ text: String, addSpecial: Bool = true, parseSpecial: Bool = true, missingBytes: MissingBytePolicy = .error
    ) throws -> [Int] {
        var ids: [Int] = []
        if addSpecial, vocabulary.addBOS, let bos = vocabulary.bosID { ids.append(bos) }
        let bytes = Array(text.utf8)
        for fragment in specials.partition(bytes, parseSpecial: parseSpecial) {
            switch fragment {
            case .token(let id):
                ids.append(id)
            case .text(let range):
                try encodeText(bytes[range], missingBytes: missingBytes, into: &ids)
            }
        }
        if addSpecial, vocabulary.addEOS, let eos = vocabulary.eosID { ids.append(eos) }
        return ids
    }

    /// The words of `text` as the pre-tokenizer cuts them, with no special-token handling: each word's UTF-8 bytes.
    /// For teaching and tests; `encode` does the same internally.
    func words(of text: String) -> [[UInt8]] {
        let bytes = Array(text.utf8)
        let (scalars, offsets) = Self.scalarsAndOffsets(of: bytes[...])
        return preTokenizer.split(scalars).map { Array(bytes[offsets[$0.lowerBound]..<offsets[$0.upperBound]]) }
    }

    /// One word through the merge loop alone, bypassing special tokens and the pre-tokenizer. For tests.
    func encodeWord(_ word: [UInt8], missingBytes: MissingBytePolicy = .error) throws -> [Int] {
        try encoder.encode(word: word[...], missingBytes: missingBytes)
    }

    // MARK: Internals

    private func encodeText(_ fragment: ArraySlice<UInt8>, missingBytes: MissingBytePolicy, into ids: inout [Int]) throws {
        let (scalars, offsets) = Self.scalarsAndOffsets(of: fragment)
        for word in preTokenizer.split(scalars) {
            let start = fragment.startIndex
            ids += try encoder.encode(
                word: fragment[(start + offsets[word.lowerBound])..<(start + offsets[word.upperBound])], missingBytes: missingBytes)
        }
    }

    /// The scalars of UTF-8 `bytes` and, for each scalar index, its byte offset from the start (one extra entry at the end).
    /// The bytes come from a Swift String cut at scalar boundaries, so they are valid UTF-8. (Not private: a test checks the
    /// length counted for every scalar, because a mistake at one of the four length boundaries would cut a word wrongly
    /// only in texts that contain exactly that scalar.)
    static func scalarsAndOffsets(of bytes: ArraySlice<UInt8>) -> ([Unicode.Scalar], [Int]) {
        let scalars = Array(String(decoding: bytes, as: UTF8.self).unicodeScalars)
        var offsets = [0]
        offsets.reserveCapacity(scalars.count + 1)
        for scalar in scalars {
            let value = scalar.value
            offsets.append(offsets[offsets.count - 1] + (value < 0x80 ? 1 : value < 0x800 ? 2 : value < 0x10000 ? 3 : 4))
        }
        return (scalars, offsets)
    }
}
