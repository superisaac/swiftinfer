// Everything that can go wrong in the tokenizer, as one typed error.
//
// Two kinds of failure share this enum because call sites are shorter that way:
//   loading  the GGUF does not describe a vocabulary this engine can use (wrong tokenizer family, malformed merges, ...)
//   use      a token ID outside the vocabulary, a byte the vocabulary cannot represent, bytes that are not UTF-8
//
// Where llama.cpp quietly drops or repairs bad input, this engine refuses it, so that a wrong tokenization is an error
// message instead of a model that answers a slightly different question (plan section 7.3, risk R1).

public enum TokenizerError: Error, Equatable, CustomStringConvertible {
    // Loading
    case missingKey(String)
    case wrongType(key: String, expected: String)
    /// `tokenizer.ggml.model` names a tokenizer family other than byte-level BPE ("gpt2" in GGUF's vocabulary).
    case unsupportedModel(String)
    /// `tokenizer.ggml.pre` is absent or names a pre-tokenizer this build does not implement.
    case unsupportedPreTokenizer(String?)
    case tokenTypesTooShort(types: Int, tokens: Int)
    case duplicateToken(text: String, first: Int, second: Int)
    case invalidMerge(index: Int, text: String, reason: String)
    case specialTokenOutOfRange(key: String, id: Int, vocabularySize: Int)

    // Use
    case invalidTokenID(Int, vocabularySize: Int)
    /// A byte of the input has no token: the vocabulary lacks the GPT-2 character that stands for it.
    case byteNotInVocabulary(UInt8)
    /// Strict decoding: the token bytes are not UTF-8. `offset` is the index of the first bad byte.
    case invalidUTF8(offset: Int)

    public var description: String {
        switch self {
        case .missingKey(let key):
            return "the file has no '\(key)', which the tokenizer needs"
        case .wrongType(let key, let expected):
            return "'\(key)' is not \(expected)"
        case .unsupportedModel(let model):
            return "tokenizer model '\(model)' is not supported: this engine reads byte-level BPE vocabularies ('gpt2')"
        case .unsupportedPreTokenizer(let name):
            let supported = PreTokenizer.allCases.map(\.ggufName).joined(separator: ", ")
            if let name {
                return "pre-tokenizer '\(name)' is not supported (supported: \(supported))"
            }
            return "the file names no pre-tokenizer ('tokenizer.ggml.pre'); supported: \(supported)"
        case .tokenTypesTooShort(let types, let tokens):
            return "'tokenizer.ggml.token_type' has \(types) entries for \(tokens) tokens"
        case .duplicateToken(let text, let first, let second):
            return "tokens \(first) and \(second) have the same text '\(text)'; a text must identify one token"
        case .invalidMerge(let index, let text, let reason):
            return "merge \(index) ('\(text)') is invalid: \(reason)"
        case .specialTokenOutOfRange(let key, let id, let size):
            return "'\(key)' is \(id), but the vocabulary has \(size) tokens"
        case .invalidTokenID(let id, let size):
            return "token ID \(id) is outside the vocabulary of \(size) tokens"
        case .byteNotInVocabulary(let byte):
            let digits = String(byte, radix: 16, uppercase: true)
            return "the vocabulary has no token for the byte 0x\(digits.count < 2 ? "0" : "")\(digits)"
        case .invalidUTF8(let offset):
            return "the token bytes are not valid UTF-8 (first bad byte at offset \(offset))"
        }
    }
}
