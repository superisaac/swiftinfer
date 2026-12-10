// Test support for M5: running one kernel on inputs a test made by hand, and the pieces the GPU tests share.
//
// A `MetalContext` is not thread-safe (its pipeline cache is a plain dictionary) and Swift Testing runs tests in parallel, so every
// test makes its own `GPU`. The kernels run through `StepEncoder`, the same code the model uses.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

struct GPU {
    let context: MetalContext

    init() throws { context = try MetalContext() }

    // MARK: Buffers

    func buffer(_ values: [Float]) throws -> MTLBuffer {
        let buffer = try context.makeBuffer(length: max(values.count, 1) * MemoryLayout<Float>.stride)
        buffer.write(values)
        return buffer
    }

    func zeros(_ count: Int) throws -> MTLBuffer { try buffer([Float](repeating: 0, count: count)) }

    /// A weight matrix as a kernel sees it: `bytes` in a buffer, `offset` bytes in.
    func weight(_ bytes: [UInt8], type: GGMLType, rows: Int, columns: Int, offset: Int = 0) throws -> WeightBinding {
        let buffer = try context.makeBuffer(length: offset + bytes.count)
        buffer.write(bytes, atByte: offset)
        return WeightBinding(buffer: buffer, offset: offset, type: type, rows: rows, columns: columns)
    }

    /// Encodes with `body`, commits one command buffer and waits for it.
    func run(_ body: (StepEncoder) throws -> Void) throws {
        let encoder = try StepEncoder(context: context)
        try body(encoder)
        try encoder.finish()
    }

    // MARK: Kernels on explicit inputs

    func embedRow(_ type: GGMLType, rows: Int, columns: Int, bytes: [UInt8], token: Int, offset: Int = 0) throws -> [Float] {
        let table = try weight(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let out = try zeros(columns)
        try run { try $0.embedRow(table, token: token, into: out) }
        return out.read(Float.self, count: columns)
    }

    func gemv(_ type: GGMLType, rows: Int, columns: Int, bytes: [UInt8], x: [Float], offset: Int = 0) throws -> [Float] {
        let matrix = try weight(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let input = try buffer(x)
        let out = try zeros(rows)
        try run { try $0.gemv(matrix, x: input, into: out) }
        return out.read(Float.self, count: rows)
    }

    func rmsNorm(_ x: [Float], gamma: [Float], epsilon: Float) throws -> [Float] {
        let weight = try weight(QuantReference.f32Bytes(gamma), type: .f32, rows: 1, columns: gamma.count)
        let input = try buffer(x)
        let out = try zeros(x.count)
        try run { $0.rmsNorm(input, weight: weight, into: out, epsilon: epsilon) }
        return out.read(Float.self, count: x.count)
    }

    func rope(
        _ x: [Float], style: RopeStyle, heads: Int, headDimension: Int, rotated: Int, position: Int, base: Double = 10_000
    ) throws -> [Float] {
        let angles = RopeAngles(position: position, rotatedFeatures: rotated, base: base)
        let vector = try buffer(x)
        let cosines = try buffer(angles.cosines.map(Float.init))
        let sines = try buffer(angles.sines.map(Float.init))
        try run {
            $0.rope(vector, cosines: cosines, sines: sines, headCount: heads, headDimension: headDimension, pairs: rotated / 2, style: style)
        }
        return vector.read(Float.self, count: x.count)
    }

    /// Attention over a cache that holds `keys[kvHead][position]` and `values[kvHead][position]` in `layer` of `layers`.
    func attention(
        query: [Float], keys: [[[Float]]], values: [[[Float]]], queryHeads: Int, layer: Int = 0, layers: Int = 1,
        capacity: Int? = nil, style: KVLayoutStyle = .headMajor
    ) throws -> [Float] {
        let kvHeads = keys.count
        let positions = keys[0].count
        let dimension = keys[0][0].count
        let layout = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: dimension,
                                  capacity: capacity ?? positions, style: style)
        let cache = try MetalKVCache(layout: layout, context: context)
        var storedKeys = [Float](repeating: 0, count: layout.elementCount)
        var storedValues = storedKeys
        for head in 0..<kvHeads {
            for position in 0..<positions {
                let start = layout.offset(layer: layer, head: head, position: position)
                for feature in 0..<dimension {
                    storedKeys[start + feature] = keys[head][position][feature]
                    storedValues[start + feature] = values[head][position][feature]
                }
            }
        }
        cache.keys.write(storedKeys)
        cache.values.write(storedValues)
        let input = try buffer(query)
        let out = try zeros(queryHeads * dimension)
        try run { $0.attention(query: input, cache: cache, layer: layer, visible: positions, queryHeadCount: queryHeads, into: out) }
        return out.read(Float.self, count: queryHeads * dimension)
    }

    func swiglu(gate: [Float], up: [Float]) throws -> [Float] {
        let out = try zeros(gate.count)
        let gateBuffer = try buffer(gate)
        let upBuffer = try buffer(up)
        try run { $0.swiglu(gate: gateBuffer, up: upBuffer, into: out, count: gate.count) }
        return out.read(Float.self, count: gate.count)
    }
}

// MARK: Hand-built weight bytes

enum WeightBytes {
    /// One Q8_0 block: a half-precision scale, then 32 signed bytes.
    static func q8Block(scale: Float, quants: [Int8]) -> [UInt8] {
        precondition(quants.count == 32, "a Q8_0 block holds 32 quants")
        let bits = Float16(scale).bitPattern
        return [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8)] + quants.map { UInt8(bitPattern: $0) }
    }

    static func bytes(of type: GGMLType, _ values: [Float]) -> [UInt8] {
        switch type {
        case .f32: return QuantReference.f32Bytes(values)
        case .f16: return QuantReference.f16Bytes(values)
        case .bf16: return QuantReference.bf16Bytes(values)
        default: preconditionFailure("not a float format: \(type.name)")
        }
    }
}

/// True when the test process runs under Metal's shader validation (`scripts/test.sh --validate`).
var isShaderValidationActive: Bool {
    ProcessInfo.processInfo.environment["MTL_SHADER_VALIDATION"] != nil
}

extension Array where Element == Float {
    /// The largest absolute difference from `other`, which must have the same length.
    func maxDifference(from other: [Float]) -> Double {
        precondition(count == other.count, "compared vectors must have the same length")
        return zip(self, other).map { abs(Double($0) - Double($1)) }.max() ?? 0
    }
}
