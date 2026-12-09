// From token IDs back to bytes and text.
//
// Course: P037 ("detokenize losslessly to bytes and conditionally to valid UTF-8 text").
//
// Three levels, because the pieces fit together this way:
//   decodeBytes   token IDs to bytes. Lossless, always succeeds for valid IDs. A token may hold half a character.
//   decode        bytes to a String. Strict: bytes that are not UTF-8 are an error, not a replacement character.
//   StreamingDecoder  for generation: tokens arrive one at a time and a character can be split across several of them
//                 (an emoji is often 3 or 4 tokens). It emits text only when whole characters are complete.
//
// What a token writes (the rules of llama.cpp's `token_to_piece` for BPE, commit 1579b0254):
//   normal       its stand-in characters mapped back to bytes (ByteUnicodeMap)
//   user-defined its text, always
//   control, unknown   their text if `renderSpecial`, nothing otherwise
//   other types  (unused, byte, undefined) nothing
//
// Deliberate differences from llama.cpp:
//   - A normal token containing a character that is not a byte stand-in is copied as its UTF-8 text, where llama.cpp
//     writes "[UNK_BYTE_0x..." followed by the whole token text. It cannot happen with a well-formed byte-level
//     vocabulary; the tokenizer test checks that neither target vocabulary has such a token.
//   - llama.cpp's `llama_detokenize` can post-process the text (`clean_up_tokenization_spaces`, on for OLMoE: " ." becomes
//     "."). That breaks the round trip decode(encode(text)) == text, so it is not done here.

extension Tokenizer {
    /// The bytes that one token writes.
    func appendBytes(ofToken id: Int, renderSpecial: Bool, to bytes: inout [UInt8]) throws {
        guard vocabulary.texts.indices.contains(id) else {
            throw TokenizerError.invalidTokenID(id, vocabularySize: vocabulary.count)
        }
        switch vocabulary.types[id] {
        case .normal:
            for scalar in vocabulary.texts[id].unicodeScalars {
                if let byte = ByteUnicodeMap.byte(forScalar: scalar.value) {
                    bytes.append(byte)
                } else {
                    bytes.append(contentsOf: String(scalar).utf8)
                }
            }
        case .userDefined:
            bytes.append(contentsOf: vocabulary.textBytes[id])
        case .control, .unknown:
            if renderSpecial { bytes.append(contentsOf: vocabulary.textBytes[id]) }
        case .undefined, .unused, .byte:
            break
        }
    }

    /// The bytes that `ids` write, in order.
    public func decodeBytes(_ ids: [Int], renderSpecial: Bool = false) throws -> [UInt8] {
        var bytes: [UInt8] = []
        for id in ids { try appendBytes(ofToken: id, renderSpecial: renderSpecial, to: &bytes) }
        return bytes
    }

    /// The text that `ids` write. Throws `TokenizerError.invalidUTF8` if the bytes are not valid UTF-8.
    public func decode(_ ids: [Int], renderSpecial: Bool = false) throws -> String {
        let bytes = try decodeBytes(ids, renderSpecial: renderSpecial)
        guard let text = String(validating: bytes, as: UTF8.self) else {
            throw TokenizerError.invalidUTF8(offset: UTF8Boundary.firstInvalidOffset(in: bytes))
        }
        return text
    }

    public func makeStreamingDecoder(renderSpecial: Bool = false) -> StreamingDecoder {
        StreamingDecoder(tokenizer: self, renderSpecial: renderSpecial)
    }
}

/// Turns a stream of tokens into text without ever emitting half a character.
///
/// `append` returns the text that is complete after that token; the bytes of an unfinished character wait for the
/// next call. `finish` flushes what is left. Bytes that can never become valid UTF-8 become U+FFFD, one per maximal
/// invalid subsequence (what `String(decoding:as:)` does). The concatenation of everything returned equals
/// `String(decoding: allBytes, as: UTF8.self)` however the tokens split the bytes; the tests check this on random splits.
public struct StreamingDecoder {
    private let tokenizer: Tokenizer
    private let renderSpecial: Bool
    private var pending: [UInt8] = []

    init(tokenizer: Tokenizer, renderSpecial: Bool) {
        self.tokenizer = tokenizer
        self.renderSpecial = renderSpecial
    }

    /// The bytes held back, waiting for the rest of a character.
    public var pendingByteCount: Int { pending.count }

    public mutating func append(_ id: Int) throws -> String {
        try tokenizer.appendBytes(ofToken: id, renderSpecial: renderSpecial, to: &pending)
        let cut = pending.count - UTF8Boundary.incompleteTailLength(of: pending)
        guard cut > 0 else { return "" }
        let text = String(decoding: pending[..<cut], as: UTF8.self)
        pending.removeFirst(cut)
        return text
    }

    /// Whatever is still pending, as text. An unfinished character becomes U+FFFD.
    public mutating func finish() -> String {
        defer { pending.removeAll() }
        return String(decoding: pending, as: UTF8.self)
    }
}

/// Facts about UTF-8 byte sequences, shared by strict decoding and the streaming decoder.
enum UTF8Boundary {
    /// How many bytes at the end of `bytes` are the start of a character that more bytes could still complete.
    /// 0 if the end of `bytes` is a character boundary, or if the last bytes can never become valid.
    static func incompleteTailLength(of bytes: [UInt8]) -> Int {
        for length in 1...3 where length <= bytes.count {
            let leadIndex = bytes.count - length
            let lead = bytes[leadIndex]
            let expected: Int
            switch lead {
            case 0xC2...0xDF: expected = 2
            case 0xE0...0xEF: expected = 3
            case 0xF0...0xF4: expected = 4
            default: continue           // an ASCII byte, a continuation byte or an invalid byte: not the start of a character
            }
            guard length < expected else { return 0 }      // the character is complete (or longer than expected)
            // Everything after the lead must be a continuation byte, and the second byte has to keep the scalar legal.
            var valid = true
            for offset in 1..<length {
                let byte = bytes[leadIndex + offset]
                let range: ClosedRange<UInt8>
                if offset == 1 {
                    switch lead {
                    case 0xE0: range = 0xA0...0xBF          // no overlong 3-byte forms
                    case 0xED: range = 0x80...0x9F          // no surrogates
                    case 0xF0: range = 0x90...0xBF          // no overlong 4-byte forms
                    case 0xF4: range = 0x80...0x8F          // nothing above U+10FFFF
                    default: range = 0x80...0xBF
                    }
                } else {
                    range = 0x80...0xBF
                }
                if !range.contains(byte) { valid = false; break }
            }
            return valid ? length : 0
        }
        return 0
    }

    /// The offset of the first byte that is not part of valid UTF-8 (the length if all of it is valid).
    static func firstInvalidOffset(in bytes: [UInt8]) -> Int {
        var offset = 0
        var iterator = bytes.makeIterator()
        var decoder = UTF8()
        while true {
            switch decoder.decode(&iterator) {
            case .scalarValue(let scalar): offset += String(scalar).utf8.count
            case .emptyInput: return offset
            case .error: return offset
            }
        }
    }
}
