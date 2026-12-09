// GPT-2's byte-to-unicode table: how a byte-level BPE vocabulary writes bytes as printable text.
//
// Course: P037 starts from raw bytes. Real vocabularies are stored as text, so each of the 256 byte values needs a
// visible stand-in that is safe in JSON and in a GGUF string: spaces, newlines and control bytes must not be invisible.
//
// The rule (from GPT-2's `bytes_to_unicode`, and the same table as llama.cpp's `unicode_byte_to_utf8_map`):
//   - the 188 bytes that already are printable Latin-1 characters stand for themselves:
//       0x21...0x7E ('!' to '~'),  0xA1...0xAC,  0xAE...0xFF
//   - the other 68 bytes (0x00...0x20, 0x7F...0xA0, 0xAD) take the scalars U+0100, U+0101, ... in byte order.
// So the space byte 0x20 is the 33rd of the 68 and becomes U+0120 'Ġ'; the newline 0x0A becomes U+010A 'Ċ'.
//
// A token's text is a string of these stand-ins. The token 'Ġworld' is the six bytes " world".

enum ByteUnicodeMap {
    /// The scalar value that stands for each byte, indexed by the byte.
    static let scalarForByte: [UInt32] = {
        var scalars = [UInt32](repeating: 0, count: 256)
        var next: UInt32 = 256
        for byte in 0..<256 {
            if isPrintable(byte) {
                scalars[byte] = UInt32(byte)
            } else {
                scalars[byte] = next
                next += 1
            }
        }
        return scalars
    }()

    private static func isPrintable(_ byte: Int) -> Bool {
        (0x21...0x7E).contains(byte) || (0xA1...0xAC).contains(byte) || (0xAE...0xFF).contains(byte)
    }

    /// The UTF-8 encoding of the stand-in for each byte: one byte for '!' to '~', two bytes for everything else
    /// (every stand-in is below U+0800).
    static let utf8ForByte: [[UInt8]] = scalarForByte.map { value in
        value < 0x80 ? [UInt8(value)] : [UInt8(0xC0 | (value >> 6)), UInt8(0x80 | (value & 0x3F))]
    }

    /// The largest stand-in, U+0143. A table this size answers "which byte is this scalar?" with one array read.
    private static let inverse: [Int16] = {
        var table = [Int16](repeating: -1, count: Int(scalarForByte.max()!) + 1)
        for (byte, scalar) in scalarForByte.enumerated() { table[Int(scalar)] = Int16(byte) }
        return table
    }()

    /// The byte that `scalar` stands for, or nil if it is not one of the 256 stand-ins.
    static func byte(forScalar scalar: UInt32) -> UInt8? {
        guard scalar < inverse.count, inverse[Int(scalar)] >= 0 else { return nil }
        return UInt8(inverse[Int(scalar)])
    }
}
