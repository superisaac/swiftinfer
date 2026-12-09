// M3 tests, part 1: GPT-2's byte-to-unicode table.
//
// A byte-level BPE vocabulary writes bytes as printable stand-ins. If the table were wrong by one entry, every token
// that contains that byte would decode to the wrong bytes and every encode would look the wrong token up: a silent,
// total failure. So the table is pinned by facts that can be checked by eye: the well-known spellings 'Ġ' for the
// space and 'Ċ' for the newline, and the rule that produces them.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M3 · byte-to-unicode map")
struct TokenizerByteMapTests {
    @Test("the 188 printable Latin-1 bytes stand for themselves")
    func printableBytesAreIdentity() {
        let printable = Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        #expect(printable.count == 188)
        for byte in printable {
            #expect(ByteUnicodeMap.scalarForByte[byte] == UInt32(byte), "byte \(byte)")
        }
    }

    @Test("the other 68 bytes take U+0100 upward, in byte order")
    func otherBytesCountUpFromU0100() {
        let others = Array(0x00...0x20) + Array(0x7F...0xA0) + [0xAD]
        #expect(others.count == 68)
        for (position, byte) in others.enumerated() {
            #expect(ByteUnicodeMap.scalarForByte[byte] == UInt32(0x100 + position), "byte \(byte)")
        }
        #expect(ByteUnicodeMap.scalarForByte.max() == 0x143)
    }

    @Test("well-known spellings: Ġ is the space, Ċ the newline")
    func wellKnownSpellings() {
        let expected: [(UInt8, UInt32, Character)] = [
            (0x00, 0x100, "\u{100}"),   // Ā
            (0x09, 0x109, "ĉ"),         // tab
            (0x0A, 0x10A, "Ċ"),         // newline
            (0x0D, 0x10D, "č"),         // carriage return
            (0x20, 0x120, "Ġ"),         // space: the first byte of nearly every word token
            (0x21, 0x21, "!"),
            (0x7F, 0x121, "ġ"),         // DEL
            (0xA0, 0x142, "ł"),         // no-break space
            (0xAD, 0x143, "Ń"),         // soft hyphen, the last stand-in
        ]
        for (byte, scalar, character) in expected {
            #expect(ByteUnicodeMap.scalarForByte[Int(byte)] == scalar, "byte \(byte)")
            #expect(Character(Unicode.Scalar(scalar)!) == character)
        }
    }

    @Test("all 256 stand-ins are different, and each maps back to its byte")
    func bijection() {
        #expect(Set(ByteUnicodeMap.scalarForByte).count == 256)
        for byte in 0..<256 {
            #expect(ByteUnicodeMap.byte(forScalar: ByteUnicodeMap.scalarForByte[byte]) == UInt8(byte))
        }
    }

    @Test("scalars that are not stand-ins have no byte")
    func nonStandIns() {
        // The space and the newline are bytes but not stand-ins: the table replaced them with Ġ and Ċ.
        for scalar: UInt32 in [0x00, 0x09, 0x0A, 0x20, 0x7F, 0xA0, 0xAD, 0x144, 0x4E00, 0x1F600, 0x10FFFF] {
            #expect(ByteUnicodeMap.byte(forScalar: scalar) == nil, "U+\(String(scalar, radix: 16, uppercase: true))")
        }
    }

    @Test("the UTF-8 form of a stand-in is one byte for '!' to '~' and two bytes for everything else")
    func utf8Lengths() {
        for byte in 0..<256 {
            let bytes = ByteUnicodeMap.utf8ForByte[byte]
            let expectedLength = (0x21...0x7E).contains(byte) ? 1 : 2
            #expect(bytes.count == expectedLength, "byte \(byte)")
            let scalar = Unicode.Scalar(ByteUnicodeMap.scalarForByte[byte])!
            #expect(bytes == Array(String(scalar).utf8), "byte \(byte)")
        }
    }

    @Test("the table agrees with an independent statement of the rule")
    func agreesWithToyRule() {
        for byte in 0..<256 {
            #expect(ByteUnicodeMap.scalarForByte[byte] == ToyTokenizer.standIn(UInt8(byte)).unicodeScalars.first!.value)
        }
    }
}
