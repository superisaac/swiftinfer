// Decoding one row of a weight matrix: from bytes in the file to Float32 numbers, or straight to a dot product.
//
// Course: P029 (symmetric INT8), P031 (int4 byte layout), P032 (dequantize, then GEMV), P033 (fused GEMV).
//
// Two ways to use a row, which must agree:
//   dequantize(row:)   decode the whole row into Float32, then multiply (P032: simple, easy to check)
//   dot(row:)          decode block by block while accumulating, never storing the row (P033: what a kernel does)
//
// The formats here are GGUF's, not the course's own. They differ in ways that look like quantization noise when
// they are wrong (plan section 4.3, and the course's own P034 warns about exactly this):
//
//   Q8_0  34 bytes per 32 weights: fp16 scale d, then 32 signed bytes.        w[j] = q[j] * d             (C3)
//   Q4_0  18 bytes per 32 weights: fp16 scale d, then 16 bytes of two nibbles.
//           w[j]      = ((byte[j] & 0x0F) - 8) * d      for j in 0..<16       (low nibbles are weights 0 to 15)
//           w[j + 16] = ((byte[j] >> 4)    - 8) * d                           (high nibbles are weights 16 to 31)   (C4)
//         The nibbles are offset-binary (0 to 15 stands for -8 to 7), not two's complement, and a byte does NOT hold two
//         adjacent weights, which is what the course's own Q4 format does.
//   F16, BF16, F32: plain little-endian numbers. BF16 is the top 16 bits of a Float32.
//
// Accumulation is in Double. This engine's CPU path is the oracle that the Metal kernels are measured against, so it
// should be more accurate than they are, not equal to them. Activations stay Float32 (C11); llama.cpp instead rounds
// them to Q8_0 before the dot product, so parity with it is by tolerance, never bit for bit.

import Foundation

public enum FormatError: Error, Equatable, CustomStringConvertible {
    /// There is no CPU decoder for this type yet.
    case unsupported(GGMLType)
    case wrongRowSize(type: GGMLType, columns: Int, expected: Int?, actual: Int)
    case lengthMismatch(what: String, expected: Int, actual: Int)
    /// A value that a computation needs to be finite (a router logit, a softmax sum) is NaN or infinite.
    case nonFinite(what: String)

    public var description: String {
        switch self {
        case .unsupported(let type):
            return "this build cannot decode \(type.name) tensors yet"
        case .wrongRowSize(let type, let columns, let expected, let actual):
            if let expected {
                return "a row of \(columns) \(type.name) weights takes \(expected) bytes, but \(actual) were given"
            }
            return "\(columns) columns is not a positive multiple of the \(type.name) block size, \(type.blockSize)"
        case .lengthMismatch(let what, let expected, let actual):
            return "\(what) has \(actual) elements, but the row has \(expected) columns"
        case .nonFinite(let what):
            return "\(what) holds a NaN or an infinity"
        }
    }
}

extension GGMLType {
    /// The types that have a CPU decoder. Q6_K and Q4_K arrive with M9.
    public var hasCPUDecoder: Bool {
        switch self {
        case .f32, .f16, .bf16, .q8_0, .q4_0: return true
        default: return false
        }
    }

    /// Decodes one row of `columns` weights into `output`.
    public func dequantize(
        row: UnsafeRawBufferPointer, columns: Int, into output: UnsafeMutableBufferPointer<Float>
    ) throws {
        try validate(row: row, columns: columns)
        guard output.count == columns else {
            throw FormatError.lengthMismatch(what: "the output", expected: columns, actual: output.count)
        }
        switch self {
        case .f32:
            for i in 0..<columns { output[i] = Float(bitPattern: row.littleEndian(UInt32.self, at: 4 * i)) }
        case .f16:
            for i in 0..<columns { output[i] = Float(Float16(bitPattern: row.littleEndian(UInt16.self, at: 2 * i))) }
        case .bf16:
            for i in 0..<columns { output[i] = Float(bitPattern: UInt32(row.littleEndian(UInt16.self, at: 2 * i)) << 16) }
        case .q8_0:
            for block in 0..<columns / 32 {
                let base = block * 34
                let scale = row.halfPrecision(at: base)
                for j in 0..<32 {
                    // An Int8 times a Float16 scale needs at most 8 + 11 bits, so the Float32 product is exact.
                    output[block * 32 + j] = Float(Int8(bitPattern: row[base + 2 + j])) * scale
                }
            }
        case .q4_0:
            for block in 0..<columns / 32 {
                let base = block * 18
                let scale = row.halfPrecision(at: base)
                for j in 0..<16 {
                    let byte = row[base + 2 + j]
                    output[block * 32 + j] = Float(Int(byte & 0x0F) - 8) * scale          // low nibble: weight j
                    output[block * 32 + j + 16] = Float(Int(byte >> 4) - 8) * scale        // high nibble: weight j + 16
                }
            }
        default:
            throw FormatError.unsupported(self)
        }
    }

    /// The dot product of one row with `x`, decoding as it goes.
    public func dot(row: UnsafeRawBufferPointer, columns: Int, with x: UnsafeBufferPointer<Float>) throws -> Float {
        try validate(row: row, columns: columns)
        guard x.count == columns else {
            throw FormatError.lengthMismatch(what: "the vector", expected: columns, actual: x.count)
        }
        var total = 0.0
        switch self {
        case .f32:
            for i in 0..<columns { total += Double(Float(bitPattern: row.littleEndian(UInt32.self, at: 4 * i))) * Double(x[i]) }
        case .f16:
            for i in 0..<columns { total += Double(Float16(bitPattern: row.littleEndian(UInt16.self, at: 2 * i))) * Double(x[i]) }
        case .bf16:
            for i in 0..<columns {
                total += Double(Float(bitPattern: UInt32(row.littleEndian(UInt16.self, at: 2 * i)) << 16)) * Double(x[i])
            }
        case .q8_0:
            for block in 0..<columns / 32 {
                let base = block * 34
                var sum = 0.0                                   // the integers times x, before the block's scale
                for j in 0..<32 { sum += Double(Int8(bitPattern: row[base + 2 + j])) * Double(x[block * 32 + j]) }
                total += Double(row.halfPrecision(at: base)) * sum
            }
        case .q4_0:
            for block in 0..<columns / 32 {
                let base = block * 18
                var sum = 0.0
                for j in 0..<16 {
                    let byte = row[base + 2 + j]
                    sum += Double(Int(byte & 0x0F) - 8) * Double(x[block * 32 + j])
                    sum += Double(Int(byte >> 4) - 8) * Double(x[block * 32 + j + 16])
                }
                total += Double(row.halfPrecision(at: base)) * sum
            }
        default:
            throw FormatError.unsupported(self)
        }
        return Float(total)
    }

    // MARK: Array forms, for tests and small callers

    public func dequantize(row: [UInt8], columns: Int) throws -> [Float] {
        // `columns` may be nonsense (negative, say). The size is allocated from it, so clamp it here and let the checks
        // inside `dequantize(row:columns:into:)` refuse the call before anything is read or written.
        var output = [Float](repeating: 0, count: max(columns, 0))
        try row.withUnsafeBytes { bytes in
            try output.withUnsafeMutableBufferPointer { try dequantize(row: bytes, columns: columns, into: $0) }
        }
        return output
    }

    public func dot(row: [UInt8], columns: Int, with x: [Float]) throws -> Float {
        try row.withUnsafeBytes { bytes in
            try x.withUnsafeBufferPointer { try dot(row: bytes, columns: columns, with: $0) }
        }
    }

    // MARK: Checks

    /// Checks the row size before any byte is read: every index below is derived from `columns`, so once the size
    /// matches, no read can leave the row.
    private func validate(row: UnsafeRawBufferPointer, columns: Int) throws {
        guard hasCPUDecoder else { throw FormatError.unsupported(self) }
        guard let expected = rowByteCount(columns: columns) else {
            throw FormatError.wrongRowSize(type: self, columns: columns, expected: nil, actual: row.count)
        }
        guard row.count == expected else {
            throw FormatError.wrongRowSize(type: self, columns: columns, expected: expected, actual: row.count)
        }
    }
}

extension UnsafeRawBufferPointer {
    /// A little-endian integer at `offset`. GGUF fields are packed, so the address may be unaligned.
    fileprivate func littleEndian<T: FixedWidthInteger & BitwiseCopyable>(_ type: T.Type, at offset: Int) -> T {
        T(littleEndian: loadUnaligned(fromByteOffset: offset, as: T.self))
    }

    /// The fp16 scale at the start of a quantized block, widened to Float32 (exact).
    fileprivate func halfPrecision(at offset: Int) -> Float {
        Float(Float16(bitPattern: littleEndian(UInt16.self, at: offset)))
    }
}
