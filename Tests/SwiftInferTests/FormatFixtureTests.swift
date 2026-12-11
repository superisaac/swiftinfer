// M2 tests, part 1: byte-exact fixtures (plan section 7.2, in the style of the course's P031).
//
// Every expected number below was worked out by hand from the format description, in the comment next to it, before
// the decoder was written. A fixture proves a representation; an approximate float comparison would not.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M2 · tensor formats: byte-exact fixtures")
struct FormatFixtureTests {
    private func decode(_ type: GGMLType, _ bytes: [UInt8], columns: Int) throws -> [Float] {
        try type.dequantize(row: bytes, columns: columns)
    }

    // MARK: Plain formats

    @Test("F32 is four little-endian bytes")
    func float32() throws {
        // 1.5 = 0x3FC00000, stored least significant byte first.
        let bytes: [UInt8] = [0x00, 0x00, 0xC0, 0x3F,    // 1.5
                              0x00, 0x00, 0x00, 0x80,    // -0.0
                              0x00, 0x00, 0x80, 0x7F]    // +infinity
        let values = try decode(.f32, bytes, columns: 3)
        #expect(values[0] == 1.5)
        #expect(values[1] == 0 && values[1].sign == .minus)
        #expect(values[2] == .infinity)
    }

    @Test("F16 patterns, including subnormals, the largest finite value and the special values")
    func float16() throws {
        // (bits, value) worked out from sign(1) exponent(5, bias 15) mantissa(10).
        let table: [(UInt16, Float)] = [
            (0x3C00, 1),                       // exponent 15 -> 2^0
            (0xC000, -2),                      // sign 1, exponent 16 -> 2^1
            (0x3555, 0.333251953125),          // 1 + 0x155/1024 = 1.3330078125, times 2^-2
            (0x0001, 5.960464477539063e-08),   // smallest subnormal: 2^-24
            (0x03FF, 6.097555160522461e-05),   // largest subnormal: 1023 * 2^-24
            (0x0400, 6.103515625e-05),         // smallest normal: 2^-14
            (0x7BFF, 65504),                   // largest finite value
            (0x7C00, .infinity),
            (0xFC00, -.infinity),
        ]
        var bytes: [UInt8] = []
        for (bits, _) in table { bytes += [UInt8(bits & 0xFF), UInt8(bits >> 8)] }
        let values = try decode(.f16, bytes, columns: table.count)
        for (index, (bits, expected)) in table.enumerated() {
            #expect(values[index] == expected, "bits 0x\(String(bits, radix: 16))")
        }
        let special = try decode(.f16, [0x00, 0x7E, 0x00, 0x80], columns: 2)     // 0x7E00 is a NaN, 0x8000 is -0
        #expect(special[0].isNaN)
        #expect(special[1] == 0 && special[1].sign == .minus)
    }

    @Test("BF16 is the top half of a Float32")
    func bfloat16() throws {
        // 0x3F80 -> 0x3F800000 = 1.0. 0x4049 -> 0x40490000: exponent 128, mantissa 0x490000/2^23 = 0.5703125,
        // so 2 * 1.5703125 = 3.140625 (BF16's nearest value to pi, which Float16 would store as 3.140625 too).
        let table: [(UInt16, Float)] = [(0x3F80, 1), (0xC000, -2), (0x4049, 3.140625), (0x7F80, .infinity)]
        var bytes: [UInt8] = []
        for (bits, _) in table { bytes += [UInt8(bits & 0xFF), UInt8(bits >> 8)] }
        let values = try decode(.bf16, bytes, columns: table.count)
        for (index, (bits, expected)) in table.enumerated() {
            #expect(values[index] == expected, "bits 0x\(String(bits, radix: 16))")
        }
        // The smallest BF16 subnormal is 2^-133, which a Float16 could not hold: the formats differ in range, not just precision.
        #expect(try decode(.bf16, [0x01, 0x00], columns: 1)[0] == Float(sign: .plus, exponent: -133, significand: 1))
    }

    // MARK: Q8_0

    /// 34 bytes: the scale 0.5 (fp16 0x3800: exponent 14 -> 2^-1), then 32 signed bytes.
    static let q8Block: [UInt8] = {
        var bytes: [UInt8] = [0x00, 0x38]
        bytes += [0x00, 0x01, 0xFF, 0x7F, 0x80, 0x10, 0xF0, 0x02]       // 0, 1, -1, 127, -128, 16, -16, 2
        bytes += [UInt8](repeating: 0, count: 24)
        return bytes
    }()

    @Test("a Q8_0 block is a half-precision scale and 32 signed bytes (plan C3)")
    func q8Block() throws {
        let values = try decode(.q8_0, Self.q8Block, columns: 32)
        // 0.5 times each byte as a signed value. -128 is allowed in a file even though the quantizer never writes it.
        #expect(Array(values[0..<8]) == [0, 0.5, -0.5, 63.5, -64, 8, -8, 1])
        #expect(values[8...].allSatisfy { $0 == 0 })
        #expect(values.count == 32)
    }

    /// Two blocks. Block 0: scale 2 (0x4000), sixteen 1s then sixteen -1s, so the weights are +2 and -2.
    /// Block 1: scale 0.25 (0x3400: exponent 13 -> 2^-2), bytes 0...31, so the weights are j/4.
    static let q8Row: [UInt8] = {
        var bytes: [UInt8] = [0x00, 0x40]
        bytes += [UInt8](repeating: 0x01, count: 16) + [UInt8](repeating: 0xFF, count: 16)
        bytes += [0x00, 0x34]
        bytes += (0..<32).map { UInt8($0) }
        return bytes
    }()

    @Test("a Q8_0 dot product across two blocks, worked out by hand")
    func q8Dot() throws {
        // x = all ones: block 0 gives 16*2 - 16*2 = 0 and block 1 gives (0+1+...+31)/4 = 496/4 = 124.
        #expect(try GGMLType.q8_0.dot(row: Self.q8Row, columns: 64, with: [Float](repeating: 1, count: 64)) == 124)
        // x = 0, 1, ..., 63: block 0 gives 2*(0+...+15) - 2*(16+...+31) = 240 - 752 = -512;
        // block 1 gives sum j/4 * (32 + j) = (32*496 + 10416)/4 = 6572, because the squares 0^2...31^2 add up to 10416.
        let ramp = (0..<64).map { Float($0) }
        #expect(try GGMLType.q8_0.dot(row: Self.q8Row, columns: 64, with: ramp) == 6060)
        // The staged form (decode the row, then multiply) must give the same answer.
        let staged = try decode(.q8_0, Self.q8Row, columns: 64)
        #expect(zip(staged, ramp).reduce(0) { $0 + $1.0 * $1.1 } == 6060)
    }

    // MARK: Q4_0

    /// Scale 1 (fp16 0x3C00), then byte j holds low nibble j and high nibble 15 - j:
    /// 0xF0, 0xE1, 0xD2, ..., 0x0F. Low nibbles are weights 0 to 15 and high nibbles are weights 16 to 31.
    static let q4Block: [UInt8] = {
        var bytes: [UInt8] = [0x00, 0x3C]
        bytes += (0..<16).map { UInt8((15 - $0) << 4 | $0) }
        return bytes
    }()

    @Test("Q4_0: low nibbles are weights 0 to 15, high nibbles are weights 16 to 31, offset by 8 (plan C4)")
    func q4NibbleOrder() throws {
        #expect(Array(Self.q4Block[2..<6]) == [0xF0, 0xE1, 0xD2, 0xC3])      // the fixture is what the comment says
        let values = try decode(.q4_0, Self.q4Block, columns: 32)
        // Weight j (j < 16) is (low nibble j) - 8 = j - 8, from -8 up to 7.
        #expect(Array(values[0..<16]) == (0..<16).map { Float($0 - 8) })
        // Weight 16 + j is (high nibble 15 - j) - 8 = 7 - j, from 7 down to -8.
        #expect(Array(values[16..<32]) == (0..<16).map { Float(7 - $0) })
    }

    @Test("the Q4_0 fixture tells the real layout from adjacent-pair packing")
    func q4FixtureIsDiscriminating() throws {
        let real = QuantReference.decodeQ4_0(Self.q4Block)
        let adjacent = QuantReference.decodeQ4_0AsAdjacentPairs(Self.q4Block)
        // The same bytes mean different weights. The first four weights show it: the real layout reads -8, -7, -6, -5
        // (low nibbles 0, 1, 2, 3 of the first bytes), adjacent pairs read -8, 7, -7, 6 (low then high nibble of byte 0, 1).
        #expect(Array(real[0..<4]) == [-8, -7, -6, -5])
        #expect(Array(adjacent[0..<4]) == [-8, 7, -7, 6])
        #expect(real != adjacent)
        // The library decoder agrees with the real layout and disagrees with the course's layout, at every weight that differs.
        let library = try decode(.q4_0, Self.q4Block, columns: 32).map(Double.init)
        #expect(library == real)
        #expect(zip(library, adjacent).filter { $0 != $1 }.count == 30)       // all but the first and the last of the 32
    }

    @Test("a negative scale flips the sign of every weight, and a nibble of 8 is zero")
    func q4NegativeScale() throws {
        // Scale -0.5 is fp16 0xB800. Byte 0 = 0x0F: low nibble 15 -> weight 0 = (15-8) * -0.5 = -3.5,
        // high nibble 0 -> weight 16 = (0-8) * -0.5 = +4. The other bytes are 0x88: nibble 8 means zero.
        var bytes: [UInt8] = [0x00, 0xB8, 0x0F]
        bytes += [UInt8](repeating: 0x88, count: 15)
        let values = try decode(.q4_0, bytes, columns: 32)
        #expect(values[0] == -3.5 && values[16] == 4)
        #expect(values.enumerated().filter { $0.offset != 0 && $0.offset != 16 }.allSatisfy { $0.element == 0 })
    }

    @Test("a Q4_0 dot product across two blocks, worked out by hand")
    func q4Dot() throws {
        // Block 0 is the fixture above (scale 1). Block 1: scale 2 (0x4000) and every byte 0x99, so every nibble is 9
        // and every weight is (9-8) * 2 = 2.
        var row = Self.q4Block
        row += [0x00, 0x40] + [UInt8](repeating: 0x99, count: 16)
        // x = all ones: block 0 adds up (-8...7) and (7...-8), which is -8 + -8 = -16; block 1 adds 32 * 2 = 64. Total 48.
        #expect(try GGMLType.q4_0.dot(row: row, columns: 64, with: [Float](repeating: 1, count: 64)) == 48)
        // x = 0...63. Block 0: sum_{j<16} (j-8)*j = 1240 - 960 = 280, and sum_{j<16} (7-j)*(16+j) = 1792 - 1080 - 1240 = -528,
        // so -248. Block 1: 2 * (32 + ... + 63) = 2 * 1520 = 3040. Total 2792.
        let ramp = (0..<64).map { Float($0) }
        #expect(try GGMLType.q4_0.dot(row: row, columns: 64, with: ramp) == 2792)
    }

    // MARK: Refusals

    @Test("a row of the wrong size, a bad column count and an undecodable type are typed errors")
    func errors() throws {
        #expect(throws: FormatError.unsupported(.q4_K)) { try GGMLType.q4_K.dequantize(row: [UInt8](repeating: 0, count: 144), columns: 256) }
        #expect(throws: FormatError.unsupported(.q4_K)) { try GGMLType.q4_K.dot(row: [], columns: 256, with: []) }
        #expect(throws: FormatError.wrongRowSize(type: .q8_0, columns: 32, expected: 34, actual: 33)) {
            try GGMLType.q8_0.dequantize(row: [UInt8](repeating: 0, count: 33), columns: 32)
        }
        #expect(throws: FormatError.wrongRowSize(type: .q8_0, columns: 33, expected: nil, actual: 34)) {
            try GGMLType.q8_0.dequantize(row: [UInt8](repeating: 0, count: 34), columns: 33)
        }
        #expect(throws: FormatError.lengthMismatch(what: "the vector", expected: 32, actual: 31)) {
            try GGMLType.q4_0.dot(row: Self.q4Block, columns: 32, with: [Float](repeating: 0, count: 31))
        }
        for error in [FormatError.unsupported(.q4_K), .wrongRowSize(type: .q8_0, columns: 33, expected: nil, actual: 34)] {
            #expect(!error.description.isEmpty)
        }
        #expect(GGMLType.allCases.filter(\.hasCPUDecoder) == [.f32, .f16, .q4_0, .q8_0, .q6_K, .bf16])
    }
}
