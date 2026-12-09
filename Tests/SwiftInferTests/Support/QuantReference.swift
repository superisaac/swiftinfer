// Test support: reference quantizers and decoders for the formats of M2, in the style of llama.cpp's own
// `quantize_row_*_ref` functions, plus a seeded random generator so that "random" tests are repeatable.
//
// The decoders here are written again from the format description, in Double, and share no code with the library.
// A decoder bug in the library therefore shows up as a disagreement, not as two copies of the same mistake.

import Foundation

/// SplitMix64: a small, well-known generator. The same seed gives the same sequence on every machine.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A value from a normal distribution (Box-Muller), times `scale`.
    mutating func gaussian(scale: Double = 1) -> Float {
        let u1 = Double.random(in: Double.leastNormalMagnitude..<1, using: &self)
        let u2 = Double.random(in: 0..<1, using: &self)
        return Float(scale * (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2))
    }

    mutating func gaussianVector(count: Int, scale: Double = 1) -> [Float] {
        (0..<count).map { _ in gaussian(scale: scale) }
    }
}

enum QuantReference {
    /// A quantized row, with the scale each block had *before* it was rounded to fp16.
    struct Encoded {
        var bytes: [UInt8]
        var exactScales: [Float]
        var blockByteCount: Int

        /// The scales as stored (rounded to fp16), read back from the bytes: what a decoder multiplies by.
        var storedScales: [Double] {
            (0..<exactScales.count).map { block in
                let at = block * blockByteCount
                return Double(Float16(bitPattern: UInt16(bytes[at]) | UInt16(bytes[at + 1]) << 8))
            }
        }
    }

    private static func halfBytes(_ value: Float) -> [UInt8] {
        let bits = Float16(value).bitPattern
        return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
    }

    /// llama.cpp `quantize_row_q8_0_ref`: scale = max|x| / 127, stored as fp16; q = round(x / scale), halves away from zero.
    static func encodeQ8_0(_ x: [Float]) -> Encoded {
        precondition(x.count % 32 == 0)
        var encoded = Encoded(bytes: [], exactScales: [], blockByteCount: 34)
        for start in stride(from: 0, to: x.count, by: 32) {
            let block = x[start..<start + 32]
            let amax = block.map { abs($0) }.max() ?? 0
            let d = amax / 127
            let id: Float = d != 0 ? 1 / d : 0
            encoded.bytes += halfBytes(d)
            for value in block { encoded.bytes.append(UInt8(bitPattern: Int8((value * id).rounded()))) }
            encoded.exactScales.append(d)
        }
        return encoded
    }

    /// llama.cpp `quantize_row_q4_0_ref`: the element with the largest magnitude keeps its sign and maps to -8, so the
    /// scale `d = max / -8` is negative when that element is positive. Codes are `(int)(x / d + 8.5)`, capped at 15.
    static func encodeQ4_0(_ x: [Float]) -> Encoded {
        precondition(x.count % 32 == 0)
        var encoded = Encoded(bytes: [], exactScales: [], blockByteCount: 18)
        for start in stride(from: 0, to: x.count, by: 32) {
            let block = Array(x[start..<start + 32])
            var amax: Float = 0, signedMax: Float = 0
            for value in block where amax < abs(value) {
                amax = abs(value)
                signedMax = value
            }
            let d = signedMax / -8
            let id: Float = d != 0 ? 1 / d : 0
            encoded.bytes += halfBytes(d)
            for j in 0..<16 {
                let low = min(15, Int8(block[j] * id + 8.5))
                let high = min(15, Int8(block[j + 16] * id + 8.5))
                encoded.bytes.append(UInt8(low) | UInt8(high) << 4)
            }
            encoded.exactScales.append(d)
        }
        return encoded
    }

    private static func scale(_ bytes: [UInt8], at index: Int) -> Double {
        Double(Float16(bitPattern: UInt16(bytes[index]) | UInt16(bytes[index + 1]) << 8))
    }

    /// Q8_0 decoded from the format description: weight = signed byte × fp16 scale.
    static func decodeQ8_0(_ bytes: [UInt8]) -> [Double] {
        precondition(bytes.count % 34 == 0)
        var values: [Double] = []
        for start in stride(from: 0, to: bytes.count, by: 34) {
            let d = scale(bytes, at: start)
            for j in 0..<32 { values.append(Double(Int8(bitPattern: bytes[start + 2 + j])) * d) }
        }
        return values
    }

    /// Q4_0 decoded from the format description: low nibbles are weights 0 to 15, high nibbles 16 to 31, minus 8, times scale.
    static func decodeQ4_0(_ bytes: [UInt8]) -> [Double] {
        precondition(bytes.count % 18 == 0)
        var values: [Double] = []
        for start in stride(from: 0, to: bytes.count, by: 18) {
            let d = scale(bytes, at: start)
            let packed = Array(bytes[start + 2..<start + 18])
            values += packed.map { Double(Int($0 & 0x0F) - 8) * d }
            values += packed.map { Double(Int($0 >> 4) - 8) * d }
        }
        return values
    }

    /// The decoder of the *course's* Q4 layout applied to GGUF bytes: weight 2k in the low nibble of byte k and weight
    /// 2k+1 in its high nibble. A fixture that cannot tell this from the real layout proves nothing (plan C4).
    static func decodeQ4_0AsAdjacentPairs(_ bytes: [UInt8]) -> [Double] {
        precondition(bytes.count % 18 == 0)
        var values: [Double] = []
        for start in stride(from: 0, to: bytes.count, by: 18) {
            let d = scale(bytes, at: start)
            for byte in bytes[start + 2..<start + 18] {
                values.append(Double(Int(byte & 0x0F) - 8) * d)
                values.append(Double(Int(byte >> 4) - 8) * d)
            }
        }
        return values
    }

    // Plain formats, encoded little-endian.

    static func f32Bytes(_ values: [Float]) -> [UInt8] {
        values.flatMap { value -> [UInt8] in withUnsafeBytes(of: value.bitPattern.littleEndian) { Array($0) } }
    }

    static func f16Bytes(_ values: [Float]) -> [UInt8] {
        values.flatMap { value -> [UInt8] in withUnsafeBytes(of: Float16(value).bitPattern.littleEndian) { Array($0) } }
    }

    /// BF16 by truncation to the high 16 bits (round-to-nearest-even is not needed for a decoder test).
    static func bf16Bytes(_ values: [Float]) -> [UInt8] {
        values.flatMap { value -> [UInt8] in
            withUnsafeBytes(of: UInt16(truncatingIfNeeded: value.bitPattern >> 16).littleEndian) { Array($0) }
        }
    }
}
