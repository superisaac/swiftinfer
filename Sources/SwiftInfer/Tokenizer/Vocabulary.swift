// The vocabulary: what each token ID is, in the file's own words.
//
// Course: P037 ("vocabulary token: (id, bytes) mapping owned by the tokenizer").
//
// GGUF keys read here:
//   tokenizer.ggml.tokens       array of strings, indexed by token ID. Byte-level BPE writes bytes as GPT-2 stand-ins
//                               (ByteUnicodeMap): the token 'Ġworld' is the bytes " world". Special tokens are plain text.
//   tokenizer.ggml.token_type   array of ints, one per token. 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte.
//                               Optional: without it every token is normal (as in llama.cpp).
//   tokenizer.ggml.bos_token_id, eos_token_id, add_bos_token, add_eos_token
//
// Texts are compared as UTF-8 bytes, not as Swift Strings. Swift's String equality is canonical equivalence ("é" equals
// "e" + U+0301), which is the wrong notion for a vocabulary: two tokens that differ in bytes are different tokens.
//
// Checks that llama.cpp does not make, on purpose (an error is better than a silently different tokenization):
//   two tokens with the same text are an error (llama.cpp asserts this too, but only with assertions enabled);
//   a special-token ID outside the vocabulary is an error.
// One thing llama.cpp does that this keeps: an empty token text is renamed '[EMPTY_<id>]', so IDs stay aligned.

/// The kind of a token, from `tokenizer.ggml.token_type` (the values are llama.cpp's `llama_token_type`).
public enum TokenType: Int, Sendable {
    case undefined = 0
    case normal = 1
    case unknown = 2
    case control = 3
    case userDefined = 4
    case unused = 5
    case byte = 6

    /// A token type outside 0...6 is "undefined", as in llama.cpp.
    init(ggufValue: Int) { self = TokenType(rawValue: ggufValue) ?? .undefined }

    /// Types whose text is matched literally in the input (see SpecialTokens): unknown, control and user-defined.
    var isMatchedInText: Bool { self == .unknown || self == .control || self == .userDefined }
}

public struct Vocabulary: Sendable {
    /// Token texts by ID. Normal tokens hold GPT-2 stand-ins; control and user-defined tokens hold plain text.
    public let texts: [String]
    public let types: [TokenType]
    public let bosID: Int?
    public let eosID: Int?
    /// Whether `encode(addSpecial: true)` puts the BOS (EOS) token first (last). Default false, as in llama.cpp.
    public let addBOS: Bool
    public let addEOS: Bool

    /// UTF-8 of each text.
    let textBytes: [[UInt8]]
    private let idForBytes: [[UInt8]: Int]

    public var count: Int { texts.count }

    init(
        texts rawTexts: [String], types: [TokenType]? = nil,
        bosID: Int? = nil, eosID: Int? = nil, addBOS: Bool = false, addEOS: Bool = false
    ) throws {
        if let types, types.count < rawTexts.count {
            throw TokenizerError.tokenTypesTooShort(types: types.count, tokens: rawTexts.count)
        }
        let texts = rawTexts.enumerated().map { $1.isEmpty ? "[EMPTY_\($0)]" : $1 }
        var textBytes: [[UInt8]] = []
        textBytes.reserveCapacity(texts.count)
        var idForBytes: [[UInt8]: Int] = [:]
        idForBytes.reserveCapacity(texts.count)
        for (id, text) in texts.enumerated() {
            let bytes = Array(text.utf8)
            if let first = idForBytes[bytes] {
                throw TokenizerError.duplicateToken(text: text, first: first, second: id)
            }
            idForBytes[bytes] = id
            textBytes.append(bytes)
        }
        for (key, id) in [("tokenizer.ggml.bos_token_id", bosID), ("tokenizer.ggml.eos_token_id", eosID)] {
            if let id, !(0..<texts.count).contains(id) {
                throw TokenizerError.specialTokenOutOfRange(key: key, id: id, vocabularySize: texts.count)
            }
        }
        if addBOS && bosID == nil { throw TokenizerError.missingKey("tokenizer.ggml.bos_token_id") }
        if addEOS && eosID == nil { throw TokenizerError.missingKey("tokenizer.ggml.eos_token_id") }

        self.texts = texts
        self.types = types.map { Array($0.prefix(texts.count)) } ?? [TokenType](repeating: .normal, count: texts.count)
        self.bosID = bosID
        self.eosID = eosID
        self.addBOS = addBOS
        self.addEOS = addEOS
        self.textBytes = textBytes
        self.idForBytes = idForBytes
    }

    /// Reads the vocabulary from a GGUF file's metadata.
    public init(file: GGUFFile) throws {
        let tokens = try Self.strings(file, "tokenizer.ggml.tokens")
        var types: [TokenType]?
        if let value = file["tokenizer.ggml.token_type"] {
            guard let elements = value.elements else {
                throw TokenizerError.wrongType(key: "tokenizer.ggml.token_type", expected: "an array")
            }
            types = try elements.map {
                guard let integer = $0.integer else {
                    throw TokenizerError.wrongType(key: "tokenizer.ggml.token_type", expected: "an array of integers")
                }
                return TokenType(ggufValue: integer)
            }
        }
        try self.init(
            texts: tokens, types: types,
            bosID: try Self.optionalInteger(file, "tokenizer.ggml.bos_token_id"),
            eosID: try Self.optionalInteger(file, "tokenizer.ggml.eos_token_id"),
            addBOS: try Self.optionalBool(file, "tokenizer.ggml.add_bos_token") ?? false,
            addEOS: try Self.optionalBool(file, "tokenizer.ggml.add_eos_token") ?? false)
    }

    /// The ID of the token with exactly these bytes, if there is one.
    func id(forBytes bytes: [UInt8]) -> Int? { idForBytes[bytes] }

    /// The ID of the token whose text is `text`, if there is one.
    public func id(forText text: String) -> Int? { idForBytes[Array(text.utf8)] }

    // MARK: Typed metadata readers (shared with the merges loader)

    static func strings(_ file: GGUFFile, _ key: String) throws -> [String] {
        guard let value = file[key] else { throw TokenizerError.missingKey(key) }
        guard let elements = value.elements else { throw TokenizerError.wrongType(key: key, expected: "an array") }
        return try elements.map {
            guard let string = $0.string else { throw TokenizerError.wrongType(key: key, expected: "an array of strings") }
            return string
        }
    }

    private static func optionalInteger(_ file: GGUFFile, _ key: String) throws -> Int? {
        guard let value = file[key] else { return nil }
        guard let integer = value.integer else { throw TokenizerError.wrongType(key: key, expected: "an integer") }
        return integer
    }

    private static func optionalBool(_ file: GGUFFile, _ key: String) throws -> Bool? {
        guard let value = file[key] else { return nil }
        guard let boolean = value.boolean else { throw TokenizerError.wrongType(key: key, expected: "a boolean") }
        return boolean
    }
}
