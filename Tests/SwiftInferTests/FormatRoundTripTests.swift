// M2 tests, part 2: how far a decoded row is from the numbers it was made from, and the two ways of using a row
// (decode then multiply, or multiply while decoding) agreeing with each other and with a second, independent decoder.
//
// The encoders and the reference decoders live in Support/QuantReference.swift and share no code with the library,
// so a mistake in the library's decoder shows up as a disagreement instead of as two copies of the same mistake.
//
// The error bounds are derived in docs/guide/02-tensor-formats.md. For Q8_0 the bound on one element is
//
//     d/2 + 127 * |d - d16|
//
// where d is the scale the quantizer computed and d16 is that scale after it was rounded to fp16 for storage.
// It is not "half a step": the quantizer divides by d but the decoder multiplies by d16, and a code as large as 127
// turns a small scale error into a large value error. One test below builds a block that exceeds half a step.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M2 · tensor formats: round trips and agreement")
struct FormatRoundTripTests {
    static let decodable: [GGMLType] = [.f32, .f16, .bf16, .q8_0, .q4_0]

    /// Encodes with the test-side reference encoders.
    static func encode(_ type: GGMLType, _ values: [Float]) -> [UInt8] {
        switch type {
        case .f32: return QuantReference.f32Bytes(values)
        case .f16: return QuantReference.f16Bytes(values)
        case .bf16: return QuantReference.bf16Bytes(values)
        case .q8_0: return QuantReference.encodeQ8_0(values).bytes
        case .q4_0: return QuantReference.encodeQ4_0(values).bytes
        default: fatalError("there is no reference encoder for \(type.name)")
        }
    }

    /// Weights with a heavy tail: mostly Gaussian, with every 211th value twelve times larger. Real weight matrices look
    /// like this, and one large element stretches the step of its whole block.
    static func weights(count: Int, scale: Double, seed: UInt64) -> [Float] {
        var generator = SplitMix64(seed: seed)
        var values = generator.gaussianVector(count: count, scale: scale)
        for index in stride(from: 7, to: count, by: 211) { values[index] *= 12 }
        return values
    }

    private func decode(_ type: GGMLType, _ bytes: [UInt8], columns: Int, outputCount: Int) throws -> [Float] {
        var output = [Float](repeating: .nan, count: outputCount)
        try bytes.withUnsafeBytes { raw in
            try output.withUnsafeMutableBufferPointer { try type.dequantize(row: raw, columns: columns, into: $0) }
        }
        return output
    }

    // MARK: Q8_0

    @Test("Q8_0 round trip: every element is within d/2 + 127·|d − d16| of the original, at any weight scale",
          arguments: [0.001, 0.02, 1.0, 30.0])
    func q8RoundTrip(weightScale: Double) throws {
        let x = Self.weights(count: 8192, scale: weightScale, seed: 0x08)
        let encoded = QuantReference.encodeQ8_0(x)
        let stored = encoded.storedScales
        let decoded = try GGMLType.q8_0.dequantize(row: encoded.bytes, columns: x.count)
        var worstFractionOfBound = 0.0     // the largest error as a fraction of its bound; the claim is that it is at most 1
        var worstInSteps = 0.0             // the largest error in units of d; shows the bound describes what really happens
        for block in 0..<x.count / 32 {
            let d = Double(encoded.exactScales[block])
            let bound = d / 2 + 127 * abs(d - stored[block])
            for index in block * 32..<(block + 1) * 32 {
                let error = abs(Double(decoded[index]) - Double(x[index]))
                worstFractionOfBound = max(worstFractionOfBound, error / bound)
                worstInSteps = max(worstInSteps, error / d)
            }
        }
        #expect(worstFractionOfBound <= 1 + 1e-3, "an element's error is \(worstFractionOfBound) times its bound")
        #expect(worstInSteps > 0.45, "the largest error is only \(worstInSteps) steps: the data is not exercising the quantizer")
    }

    @Test("rounding the scale to fp16 can push one element past half a step, and the stated bound still holds")
    func q8ScaleRoundingPastHalfStep() throws {
        // d = 1.0003 lies between the fp16 numbers 1.0 and 1.0009765625 and is nearer 1.0, so the stored scale is smaller
        // than the one the codes were computed with, and every code is decoded slightly low.
        let d: Float = 1.0003
        var x = [Float](repeating: 0, count: 32)
        x[0] = 127 * d          // the largest element: code 127
        x[1] = 126.49 * d       // 126.49 steps, just under the halfway point 126.5: code 126
        let encoded = QuantReference.encodeQ8_0(x)
        #expect(Array(encoded.bytes[0..<4]) == [0x00, 0x3C, 127, 126], "the block is not the one this test describes")

        let decoded = try GGMLType.q8_0.dequantize(row: encoded.bytes, columns: 32)
        let step = Double(encoded.exactScales[0])
        let error = abs(Double(decoded[1]) - Double(x[1]))
        #expect(error > step / 2, "error \(error) does not exceed half a step, \(step / 2): the example no longer shows the effect")
        let bound = step / 2 + 127 * abs(step - encoded.storedScales[0])
        #expect(error <= bound, "error \(error) is outside the stated bound \(bound)")
    }

    // MARK: Q4_0

    @Test("Q4_0 round trip: within |d|/2 + 8·|d − d16|, or |d| + 8·|d − d16| for an element the quantizer had to clamp",
          arguments: [0.001, 0.02, 1.0, 30.0])
    func q4RoundTrip(weightScale: Double) throws {
        let x = Self.weights(count: 8192, scale: weightScale, seed: 0x04)
        let encoded = QuantReference.encodeQ4_0(x)
        let stored = encoded.storedScales
        let decoded = try GGMLType.q4_0.dequantize(row: encoded.bytes, columns: x.count)
        var worstFractionOfBound = 0.0
        var worstInSteps = 0.0
        for block in 0..<x.count / 32 {
            let d = Double(encoded.exactScales[block])
            for index in block * 32..<(block + 1) * 32 {
                // Where the element falls on the grid of codes 0...15. The grid reaches 16 for an element as large as the
                // block's extreme but of the opposite sign, and 16 does not exist: from 15.5 up the code is clamped to 15.
                let position = Double(x[index]) / d + 8
                let steps = position >= 15.5 ? 1.0 : 0.5
                let bound = steps * abs(d) + 8 * abs(d - stored[block])
                let error = abs(Double(decoded[index]) - Double(x[index]))
                worstFractionOfBound = max(worstFractionOfBound, error / bound)
                worstInSteps = max(worstInSteps, error / abs(d))
            }
        }
        #expect(worstFractionOfBound <= 1 + 1e-3, "an element's error is \(worstFractionOfBound) times its bound")
        #expect(worstInSteps > 0.45, "the largest error is only \(worstInSteps) steps: the data is not exercising the quantizer")
    }

    @Test("Q4_0 has no +8 level: the element opposite the block's extreme is clamped, a full step short")
    func q4ClampsTheOppositeExtreme() throws {
        var x = [Float](repeating: 0, count: 32)
        x[0] = 1.0      // the largest magnitude: it takes code 0 (that is -8) and fixes the scale at 1 / -8 = -0.125
        x[1] = -1.0     // as large but opposite: it would need code 16 (that is +8), which a nibble cannot hold
        let encoded = QuantReference.encodeQ4_0(x)
        // fp16 -0.125 is 0xB000. Byte 0 holds the codes of weights 0 and 16 (0 and 8), byte 1 those of weights 1 and 17
        // (15 and 8), and the remaining bytes are two zeros each: code 8 is zero.
        #expect(Array(encoded.bytes[0..<4]) == [0x00, 0xB0, 0x80, 0x8F])
        #expect(Array(encoded.bytes[4...]) == [UInt8](repeating: 0x88, count: 14))
        let decoded = try GGMLType.q4_0.dequantize(row: encoded.bytes, columns: 32)
        #expect(decoded[0] == 1.0)           // (0 - 8) * -0.125
        #expect(decoded[1] == -0.875)        // (15 - 8) * -0.125: one full step short of -1
        #expect(decoded[2...].allSatisfy { $0 == 0 })
    }

    // MARK: Quantizer fixed points

    @Test("a row the quantizer wrote is a fixed point: decode, quantize again, get the same bytes",
          arguments: [GGMLType.q8_0, .q4_0])
    func reEncodingIsTheIdentity(type: GGMLType) throws {
        // A quantizer's output always uses the extreme code, so decoding recovers the scale exactly (the largest decoded
        // value is code * d16, and dividing by the code gives d16 back). This is what the real-file test relies on.
        for seed in 1...6 as ClosedRange<UInt64> {
            var x = Self.weights(count: 4096, scale: 0.03, seed: seed)
            for index in 64..<96 { x[index] = 0 }                      // one all-zero block: a scale of zero
            let written = Self.encode(type, x)
            let decoded = try type.dequantize(row: written, columns: x.count)
            // The reference encoder traps on a NaN, so a broken decoder must fail here, not crash the run.
            guard decoded.allSatisfy({ $0.isFinite }) else {
                Issue.record("seed \(seed): the decoder made a NaN or an infinity from a valid row")
                continue
            }
            #expect(Self.encode(type, decoded) == written, "seed \(seed)")
        }
    }

    @Test("an all-zero block stores scale +0 in Q8_0 and -0 in Q4_0, whose scale is max / -8")
    func allZeroBlocks() throws {
        let zeros = [Float](repeating: 0, count: 32)
        #expect(QuantReference.encodeQ8_0(zeros).bytes == [0x00, 0x00] + [UInt8](repeating: 0, count: 32))
        #expect(QuantReference.encodeQ4_0(zeros).bytes == [0x00, 0x80] + [UInt8](repeating: 0x88, count: 16))
        for type in [GGMLType.q8_0, .q4_0] {
            let decoded = try type.dequantize(row: Self.encode(type, zeros), columns: 32)
            #expect(decoded.allSatisfy { $0 == 0 })
        }
    }

    // MARK: Agreement

    @Test("the fused dot and decode-then-multiply agree", arguments: decodable)
    func fusedMatchesStaged(type: GGMLType) throws {
        var generator = SplitMix64(seed: 0xD07 ^ UInt64(type.rawValue))
        for trial in 0..<25 {
            let columns = 32 * Int.random(in: 1...48, using: &generator)
            let bytes = Self.encode(type, Self.weights(count: columns, scale: 0.05, seed: generator.next()))
            let x = generator.gaussianVector(count: columns)
            let staged = try type.dequantize(row: bytes, columns: columns)
            let fused = try type.dot(row: bytes, columns: columns, with: x)
            var expected = 0.0, magnitude = 0.0
            for (weight, value) in zip(staged, x) {
                expected += Double(weight) * Double(value)
                magnitude += abs(Double(weight) * Double(value))
            }
            // Both sum in Double, so they differ only by the last rounding to Float and by summation order.
            #expect(abs(Double(fused) - expected) <= 1e-6 * magnitude, "trial \(trial), \(columns) columns: \(fused) against \(expected)")
        }
    }

    @Test("the library decoders agree, bit for bit, with the independent reference decoders", arguments: decodable)
    func agreesWithTheReferenceDecoder(type: GGMLType) throws {
        let x = Self.weights(count: 2048, scale: 0.05, seed: 0xA1)
        let bytes = Self.encode(type, x)
        let decoded = try type.dequantize(row: bytes, columns: x.count)
        let reference: [Double]
        switch type {
        case .f32: reference = x.map(Double.init)
        case .f16: reference = x.map { Double(Float16($0)) }
        case .bf16: reference = x.map { Double(Float(bitPattern: $0.bitPattern & 0xFFFF_0000)) }   // the top 16 bits
        case .q8_0: reference = QuantReference.decodeQ8_0(bytes)
        case .q4_0: reference = QuantReference.decodeQ4_0(bytes)
        default: fatalError("no reference for \(type.name)")
        }
        #expect(decoded.map(Double.init) == reference)
    }

    @Test("a row can start at any address, not only an aligned one (GGUF fields are packed)", arguments: decodable)
    func unalignedRows(type: GGMLType) throws {
        let x = Self.weights(count: 256, scale: 0.05, seed: 0xA2)
        let bytes = Self.encode(type, x)
        let expectedRow = try type.dequantize(row: bytes, columns: x.count)
        let expectedDot = try type.dot(row: bytes, columns: x.count, with: x)
        let storage = UnsafeMutableRawBufferPointer.allocate(byteCount: bytes.count + 8, alignment: 16)
        defer { storage.deallocate() }
        for shift in 0..<8 {
            let region = UnsafeMutableRawBufferPointer(rebasing: storage[shift..<shift + bytes.count])
            region.copyBytes(from: bytes)
            var output = [Float](repeating: .nan, count: x.count)
            try output.withUnsafeMutableBufferPointer {
                try type.dequantize(row: UnsafeRawBufferPointer(region), columns: x.count, into: $0)
            }
            #expect(output == expectedRow, "decode at shift \(shift)")
            let dot = try x.withUnsafeBufferPointer {
                try type.dot(row: UnsafeRawBufferPointer(region), columns: x.count, with: $0)
            }
            #expect(dot == expectedDot, "dot at shift \(shift)")
        }
    }

    @Test("dequantize writes every output element", arguments: decodable)
    func fillsTheWholeOutput(type: GGMLType) throws {
        let bytes = Self.encode(type, Self.weights(count: 128, scale: 0.05, seed: 0xA3))
        let output = try decode(type, bytes, columns: 128, outputCount: 128)      // pre-filled with NaN
        #expect(!output.contains { $0.isNaN })
    }

    // MARK: Refusals

    @Test("an output of the wrong size, and a column count that is not a positive block multiple, are typed errors")
    func shapesAreChecked() throws {
        let bytes = Self.encode(.q8_0, Self.weights(count: 64, scale: 0.05, seed: 0xA4))
        #expect(throws: FormatError.lengthMismatch(what: "the output", expected: 64, actual: 63)) {
            try decode(.q8_0, bytes, columns: 64, outputCount: 63)
        }
        #expect(throws: FormatError.wrongRowSize(type: .f32, columns: 0, expected: nil, actual: 0)) {
            try GGMLType.f32.dequantize(row: [], columns: 0)
        }
        #expect(throws: FormatError.wrongRowSize(type: .f32, columns: -4, expected: nil, actual: 16)) {
            try GGMLType.f32.dequantize(row: [UInt8](repeating: 0, count: 16), columns: -4)
        }
        #expect(throws: FormatError.wrongRowSize(type: .q4_0, columns: 48, expected: nil, actual: 27)) {
            try GGMLType.q4_0.dequantize(row: [UInt8](repeating: 0, count: 27), columns: 48)
        }
    }

    @Test("a row is exactly its size: spare bytes are refused as firmly as missing ones")
    func rowsAreExactlyTheirSize() {
        // The decoders compute every index from `columns` and rely on the row being exactly that long (the check is what
        // makes the plain loops safe), so a row that is too long is a caller's mistake worth reporting, not tolerating.
        #expect(throws: FormatError.wrongRowSize(type: .q8_0, columns: 32, expected: 34, actual: 35)) {
            try GGMLType.q8_0.dequantize(row: [UInt8](repeating: 0, count: 35), columns: 32)
        }
        #expect(throws: FormatError.wrongRowSize(type: .q4_0, columns: 32, expected: 18, actual: 19)) {
            try GGMLType.q4_0.dot(row: [UInt8](repeating: 0, count: 19), columns: 32, with: [Float](repeating: 0, count: 32))
        }
        #expect(throws: FormatError.wrongRowSize(type: .f32, columns: 4, expected: 16, actual: 20)) {
            try GGMLType.f32.dequantize(row: [UInt8](repeating: 0, count: 20), columns: 4)
        }
    }

    @Test("every error message says what is wrong")
    func errorMessages() {
        #expect(FormatError.unsupported(.q6_K).description == "this build cannot decode Q6_K tensors yet")
        #expect(FormatError.wrongRowSize(type: .q8_0, columns: 32, expected: 34, actual: 33).description
                == "a row of 32 Q8_0 weights takes 34 bytes, but 33 were given")
        #expect(FormatError.wrongRowSize(type: .q8_0, columns: 33, expected: nil, actual: 34).description
                == "33 columns is not a positive multiple of the Q8_0 block size, 32")
        #expect(FormatError.lengthMismatch(what: "the vector", expected: 32, actual: 31).description
                == "the vector has 31 elements, but the row has 32 columns")
    }
}
