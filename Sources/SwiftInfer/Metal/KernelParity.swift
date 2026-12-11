// KernelParity: every Metal kernel, run on random data and compared with its CPU function (course P004, P010, P015, P023; plan
// verification layer 4 and the `check` command).
//
// One method per kernel. Each builds random inputs, runs the kernel through the same `StepEncoder` methods that the model uses
// (so what is checked is what runs), runs the CPU function of the same name on the same bytes, and reports how far apart the two
// are. The CPU functions sum in Double (D16) and the kernels in Float32 (D7), so the two agree to rounding and not bit for bit (C11):
// the pass rule is `CaptureTolerance.standard`, 4e-5 absolute plus 8e-5 relative, calibrated and reported in the guide.
//
// The weights are random *bytes in the file's format*, not quantized random floats: a block of Q8_0 is a random half-precision
// scale and 32 random signed bytes. Both sides decode the same bytes, so no quantizer is needed and no format is favored.
// Inputs are scaled the way a real model's are (weights about 1/sqrt(columns), activations about 1), so that errors are meaningful.

import Foundation
import Metal

/// The outcome of one kernel on one set of shapes.
public struct ParityResult: Sendable {
    public let kernel: String
    public let shape: String
    public let difference: CaptureDifference

    public var passed: Bool { difference.withinTolerance }
}

/// Random numbers for the checks: SplitMix64 behind a few distributions.
struct ParityRandom {
    private var generator: SeededGenerator

    init(seed: UInt64) { generator = SeededGenerator(seed: seed) }

    mutating func uniform() -> Double { generator.nextUnit() }

    /// Standard normal, by the Box-Muller transform.
    mutating func gaussian() -> Double {
        let first = max(uniform(), 1e-300)
        let second = uniform()
        return (-2 * log(first)).squareRoot() * cos(2 * Double.pi * second)
    }

    mutating func floats(_ count: Int, scale: Double = 1, offset: Double = 0) -> [Float] {
        (0..<count).map { _ in Float(offset + scale * gaussian()) }
    }

    /// The bytes of a random `rows` x `columns` matrix in `type`, whose weights are about `scale` in size.
    mutating func matrixBytes(type: GGMLType, rows: Int, columns: Int, scale: Double) -> [UInt8] {
        var bytes: [UInt8] = []
        func append16(_ value: UInt16) { bytes += [UInt8(truncatingIfNeeded: value), UInt8(truncatingIfNeeded: value >> 8)] }
        func append32(_ value: UInt32) { append16(UInt16(truncatingIfNeeded: value)); append16(UInt16(truncatingIfNeeded: value >> 16)) }
        switch type {
        case .f32:
            for _ in 0..<rows * columns { append32(Float(scale * gaussian()).bitPattern) }
        case .f16:
            for _ in 0..<rows * columns { append16(Float16(Float(scale * gaussian())).bitPattern) }
        case .bf16:
            for _ in 0..<rows * columns { append16(UInt16(truncatingIfNeeded: Float(scale * gaussian()).bitPattern >> 16)) }
        case .q4_0:
            precondition(columns % 32 == 0, "a Q4_0 row is a whole number of 32-weight blocks")
            for _ in 0..<rows * columns / 32 {
                append16(Float16(Float(scale / 8 * (0.5 + uniform()))).bitPattern)
                for _ in 0..<16 { bytes.append(UInt8(truncatingIfNeeded: Int((uniform() * 256).rounded(.down)))) }
            }
        case .q6_K:
            precondition(columns % 256 == 0, "a Q6_K row is a whole number of 256-weight blocks")
            for _ in 0..<rows * columns / 256 {
                for _ in 0..<128 { bytes.append(UInt8(truncatingIfNeeded: Int((uniform() * 256).rounded(.down)))) }   // ql
                for _ in 0..<64 { bytes.append(UInt8(truncatingIfNeeded: Int((uniform() * 256).rounded(.down)))) }    // qh
                for _ in 0..<16 { bytes.append(UInt8(bitPattern: Int8(truncatingIfNeeded: 1 + Int((uniform() * 8).rounded(.down))))) }  // scales
                append16(Float16(Float(scale / 64 * (0.5 + uniform()))).bitPattern)                                  // d
            }
        case .q8_0:
            precondition(columns % 32 == 0, "a Q8_0 row is a whole number of 32-weight blocks")
            for _ in 0..<rows * columns / 32 {
                // Quants are uniform in -127...127 (standard deviation 73), so d = scale / 73 gives weights of about `scale`.
                append16(Float16(Float(scale / 73 * (0.5 + uniform()))).bitPattern)
                for _ in 0..<32 { bytes.append(UInt8(bitPattern: Int8(truncatingIfNeeded: Int((uniform() * 255).rounded(.down)) - 127))) }
            }
        default:
            preconditionFailure("the Metal backend has no kernel for \(type.name)")
        }
        return bytes
    }
}

public struct KernelParity {
    public let context: MetalContext
    public var tolerance: CaptureTolerance
    private let kernels: KernelSet

    public init(context: MetalContext, tolerance: CaptureTolerance = .standard) throws {
        self.context = context
        self.tolerance = tolerance
        kernels = try KernelSet(context: context)
    }

    // MARK: Plumbing

    private func encoder() throws -> StepEncoder { try StepEncoder(context: context, kernels: kernels) }

    private func upload(_ values: [Float]) throws -> MTLBuffer {
        let buffer = try context.makeBuffer(length: max(values.count, 1) * MemoryLayout<Float>.stride)
        buffer.write(values)
        return buffer
    }

    private func empty(floats count: Int) throws -> MTLBuffer {
        try context.makeBuffer(length: max(count, 1) * MemoryLayout<Float>.stride)
    }

    /// A weight matrix as the file would present it: the bytes in a buffer, `offset` bytes in.
    private func upload(_ bytes: [UInt8], type: GGMLType, rows: Int, columns: Int, offset: Int) throws -> WeightBinding {
        let buffer = try context.makeBuffer(length: offset + bytes.count)
        buffer.write(bytes, atByte: offset)
        return WeightBinding(buffer: buffer, offset: offset, type: type, rows: rows, columns: columns)
    }

    private func result(_ kernel: String, _ shape: String, expected: [Float], actual: [Float]) -> ParityResult {
        ParityResult(kernel: kernel, shape: shape, difference: CaptureDifference(
            name: kernel, reference: expected, candidate: actual, tolerance: tolerance))
    }

    private func suffix(_ type: GGMLType) -> String { type.kernelSuffix ?? type.name.lowercased() }

    // MARK: Kernels

    /// `embed_row_*`: one row of a table, decoded.
    public func embedRow(type: GGMLType, rows: Int, columns: Int, token: Int, offset: Int = 0, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 0.5)
        let table = try upload(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let out = try empty(floats: columns)
        let step = try encoder()
        try step.embedRow(table, token: token, into: out)
        try step.finish()
        let rowBytes = try required(type.rowByteCount(columns: columns))
        let expected = try type.dequantize(row: Array(bytes[token * rowBytes ..< (token + 1) * rowBytes]), columns: columns)
        return result("embed_row_" + suffix(type), "row \(token) of \(rows) x \(columns), offset \(offset)",
                      expected: expected, actual: out.read(Float.self, count: columns))
    }

    /// `rmsnorm`.
    public func rmsNorm(count: Int, epsilon: Float = 1e-5, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        // Not zero-mean, so that the mean of the squares is far from zero, and a gamma around 1 like a trained one.
        let x = random.floats(count, scale: 2, offset: 0.3)
        let gamma = random.floats(count, scale: 0.2, offset: 1)
        let weight = try upload(gammaBytes(gamma), type: .f32, rows: 1, columns: count, offset: 32)
        let input = try upload(x)
        let out = try empty(floats: count)
        let step = try encoder()
        step.rmsNorm(input, weight: weight, into: out, epsilon: epsilon)
        try step.finish()
        return result("rmsnorm", "\(count) features", expected: cpuRMSNorm(x, weight: gamma, epsilon: epsilon),
                      actual: out.read(Float.self, count: count))
    }

    /// `gemv_*`: `rows` dot products of `columns` weights with a vector.
    public func gemv(type: GGMLType, rows: Int, columns: Int, offset: Int = 0, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 1 / Double(columns).squareRoot())
        let x = random.floats(columns)
        let weight = try upload(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let input = try upload(x)
        let out = try empty(floats: rows)
        let step = try encoder()
        try step.gemv(weight, x: input, into: out)
        try step.finish()

        let rowBytes = try required(type.rowByteCount(columns: columns))
        let expected: [Float] = try bytes.withUnsafeBytes { matrix in
            try x.withUnsafeBufferPointer { vector in
                try (0..<rows).map { row in
                    try type.dot(row: UnsafeRawBufferPointer(rebasing: matrix[row * rowBytes ..< (row + 1) * rowBytes]),
                                 columns: columns, with: vector)
                }
            }
        }
        return result("gemv_" + suffix(type), "\(rows) rows x \(columns) columns, offset \(offset)",
                      expected: expected, actual: out.read(Float.self, count: rows))
    }

    /// `rope_norm` and `rope_neox`: heads rotated in place, the first `rotatedFeatures` of each.
    public func rope(
        style: RopeStyle, heads: Int, headDimension: Int, rotatedFeatures: Int, position: Int, base: Double = 10_000, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let x = random.floats(heads * headDimension)
        let angles = RopeAngles(position: position, rotatedFeatures: rotatedFeatures, base: base)
        let vector = try upload(x)
        let cosines = try upload(angles.cosines.map(Float.init))
        let sines = try upload(angles.sines.map(Float.init))
        let step = try encoder()
        step.rope(vector, cosines: cosines, sines: sines, headCount: heads, headDimension: headDimension,
                  pairs: rotatedFeatures / 2, style: style)
        try step.finish()
        var expected = x
        cpuRope(&expected, angles: angles, headCount: heads, headDimension: headDimension, style: style)
        return result("rope_" + style.rawValue, "\(heads) heads of \(headDimension), \(rotatedFeatures) rotated, position \(position)",
                      expected: expected, actual: vector.read(Float.self, count: x.count))
    }

    /// `kv_append`: one position of one layer written into a cache that is otherwise full of a marker value. Both stores are
    /// compared whole, so a write to the wrong slot, the wrong layer or the wrong store shows as a difference.
    public func kvAppend(layers: Int, heads: Int, headDimension: Int, capacity: Int, layer: Int, position: Int,
                         style: KVLayoutStyle = .headMajor, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let layout = try KVLayout(layerCount: layers, headCount: heads, headDimension: headDimension, capacity: capacity, style: style)
        let cache = try MetalKVCache(layout: layout, context: context)
        let marker: Float = -7.5
        cache.keys.write([Float](repeating: marker, count: layout.elementCount))
        cache.values.write([Float](repeating: marker, count: layout.elementCount))
        let key = random.floats(heads * headDimension)
        let value = random.floats(heads * headDimension)
        let step = try encoder()
        step.kvAppend(key: try upload(key), value: try upload(value), cache: cache, layer: layer, position: position)
        try step.finish()

        var expectedKeys = [Float](repeating: marker, count: layout.elementCount)
        var expectedValues = expectedKeys
        for head in 0..<heads {
            let start = layout.offset(layer: layer, head: head, position: position)
            for feature in 0..<headDimension {
                expectedKeys[start + feature] = key[head * headDimension + feature]
                expectedValues[start + feature] = value[head * headDimension + feature]
            }
        }
        return result("kv_append", "\(layers) layers, \(heads) heads of \(headDimension), \(capacity) positions: layer \(layer), position \(position)",
                      expected: expectedKeys + expectedValues,
                      actual: cache.keys.read(Float.self, count: layout.elementCount) + cache.values.read(Float.self, count: layout.elementCount))
    }

    /// `attention_decode`: one query over `visible` cached positions. Every layer holds random keys and values, and the
    /// positions of the GPU cache past `visible` hold huge values, so reading beyond the visible ones changes the answer.
    public func attention(
        layers: Int, kvHeads: Int, queryHeads: Int, headDimension: Int, capacity: Int, layer: Int, visible: Int,
        style: KVLayoutStyle = .headMajor, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let layout = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: headDimension, capacity: capacity, style: style)
        var oracle = CPUKVCache(layout: layout)
        for layerIndex in 0..<layers {
            for position in 0..<visible {
                try oracle.append(layer: layerIndex, position: position,
                                  key: random.floats(kvHeads * headDimension), value: random.floats(kvHeads * headDimension))
            }
        }
        var keys = oracle.keys
        var values = oracle.values
        for layerIndex in 0..<layers {
            for head in 0..<kvHeads {
                for position in visible..<capacity {
                    let start = layout.offset(layer: layerIndex, head: head, position: position)
                    for feature in 0..<headDimension {
                        keys[start + feature] = 1e4
                        values[start + feature] = 1e4
                    }
                }
            }
        }
        let cache = try MetalKVCache(layout: layout, context: context)
        cache.keys.write(keys)
        cache.values.write(values)

        let query = random.floats(queryHeads * headDimension)
        let out = try empty(floats: queryHeads * headDimension)
        let step = try encoder()
        step.attention(query: try upload(query), cache: cache, layer: layer, visible: visible, queryHeadCount: queryHeads, into: out)
        try step.finish()
        let expected = cpuAttention(query: query, cache: oracle, layer: layer, visible: visible, queryHeadCount: queryHeads)
        return result("attention_decode",
                      "\(queryHeads) query and \(kvHeads) KV heads of \(headDimension), \(visible) of \(capacity) positions, layer \(layer) of \(layers)",
                      expected: expected, actual: out.read(Float.self, count: expected.count))
    }

    /// `moe_router_topk`: the softmax and the selection. The ids are compared exactly (a difference of one would be a mismatch far
    /// beyond the tolerance) and the weights within it.
    public func moeRouterTopK(
        expertCount: Int, usedCount: Int, renormalize: Bool = false, scale: Float = 1, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let logits = random.floats(expertCount, scale: 3)
        let expectedRoute = try cpuRoute(
            layer: 0, logits: logits, usedCount: usedCount, renormalize: renormalize, scale: scale)
        let logitsBuffer = try upload(logits)
        let ids = try context.makeBuffer(length: usedCount * MemoryLayout<UInt32>.stride)
        let weights = try empty(floats: usedCount)
        let step = try encoder()
        step.moeRouterTopK(logits: logitsBuffer, ids: ids, idsOffset: 0, weights: weights, weightsOffset: 0,
                          expertCount: expertCount, usedCount: usedCount, renormalize: renormalize, scale: scale)
        try step.finish()
        let actualIDs = ids.read(UInt32.self, count: usedCount).map { Float($0) }
        let actualWeights = weights.read(Float.self, count: usedCount)
        return result("moe_router_topk", "\(expertCount) experts, top \(usedCount), renormalize \(renormalize), scale \(scale)",
                      expected: expectedRoute.expertIDs.map { Float($0) } + expectedRoute.weights,
                      actual: actualIDs + actualWeights)
    }

    /// `gemv_*_experts`: one expert's slab of a 3-D tensor, addressed by an id that lives in a buffer (plan C2 and D8).
    public func gemvExperts(
        type: GGMLType, experts: Int, rowsPerExpert: Int, columns: Int, slot: Int, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let rows = experts * rowsPerExpert
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 1 / Double(columns).squareRoot())
        let x = random.floats(columns)
        var ids = (0..<slot + 1).map { _ in UInt32(Int(random.uniform() * Double(experts)) % experts) }
        ids[slot] = UInt32(slot % experts)
        let weight = try upload(bytes, type: type, rows: rows, columns: columns, offset: 0)
        let input = try upload(x)
        let out = try empty(floats: rowsPerExpert)
        let idBuffer = try context.makeBuffer(length: ids.count * MemoryLayout<UInt32>.stride)
        idBuffer.write(ids)
        let rowBytes = try required(type.rowByteCount(columns: columns))
        let step = try encoder()
        try step.gemvExperts(weight, x: input, xOffset: 0, into: out, yOffset: 0, ids: idBuffer, idsOffset: 0,
                             slot: slot, slabBytes: rowBytes * rowsPerExpert, rowsPerExpert: rowsPerExpert)
        try step.finish()
        let expert = Int(ids[slot])
        let expected: [Double] = try bytes.withUnsafeBytes { matrix in
            try x.withUnsafeBufferPointer { vector in
                try (0..<rowsPerExpert).map { row in
                    let start = (expert * rowsPerExpert + row) * rowBytes
                    return Double(try type.dot(row: UnsafeRawBufferPointer(rebasing: matrix[start ..< start + rowBytes]),
                                               columns: columns, with: vector))
                }
            }
        }
        return result("gemv_" + suffix(type) + "_experts",
                      "\(experts) experts of \(rowsPerExpert) x \(columns), expert \(expert) in slot \(slot)",
                      expected: expected.map(Float.init), actual: out.read(Float.self, count: rowsPerExpert))
    }

    /// `moe_combine`: the weighted sum of the selected experts' outputs, before the residual.
    public func moeCombine(usedCount: Int, count: Int, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let outputs = random.floats(usedCount * count)
        let weights = random.floats(usedCount, scale: 0.2)
        let outputsBuffer = try upload(outputs)
        let weightsBuffer = try upload(weights)
        let out = try empty(floats: count)
        let step = try encoder()
        step.moeCombine(expertOutputs: outputsBuffer, weights: weightsBuffer, weightsOffset: 0,
                        usedCount: usedCount, count: count, into: out)
        try step.finish()
        let expected = (0..<count).map { feature in
            (0..<usedCount).reduce(0.0) { $0 + Double(weights[$1]) * Double(outputs[$1 * count + feature]) }
        }
        return result("moe_combine", "\(usedCount) experts of \(count) features", expected: expected.map(Float.init),
                      actual: out.read(Float.self, count: count))
    }

    /// `swiglu`.
    public func swiglu(count: Int, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let gate = random.floats(count, scale: 3)
        let up = random.floats(count)
        let out = try empty(floats: count)
        let step = try encoder()
        step.swiglu(gate: try upload(gate), up: try upload(up), into: out, count: count)
        try step.finish()
        return result("swiglu", "\(count) features", expected: cpuSwiGLU(gate: gate, up: up), actual: out.read(Float.self, count: count))
    }

    /// `add_residual`.
    public func addResidual(count: Int, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let x = random.floats(count, scale: 4)
        let y = random.floats(count)
        let stream = try upload(x)
        let step = try encoder()
        step.addResidual(stream, try upload(y), count: count)
        try step.finish()
        return result("add_residual", "\(count) features", expected: cpuAdd(x, y), actual: stream.read(Float.self, count: count))
    }

    // MARK: The standard suite

    /// Every kernel on shapes taken from SmolLM2 (576 wide, 9 query and 3 KV heads of 64, a 1,536-wide feed-forward and a 49,152-word
    /// vocabulary) and on ragged ones that no model has: sizes that are not a multiple of a threadgroup, a simdgroup or a block.
    public func standardSuite() throws -> [ParityResult] {
        var results: [ParityResult] = []
        for type in [GGMLType.f32, .f16, .bf16, .q8_0] {
            results.append(try embedRow(type: type, rows: 100, columns: 576, token: 37, offset: 64))
        }
        for count in [576, 1, 33, 4096] { results.append(try rmsNorm(count: count)) }
        for type in [GGMLType.f32, .f16, .bf16, .q8_0] {
            results.append(try gemv(type: type, rows: 576, columns: 576, offset: 96))
            results.append(try gemv(type: type, rows: 7, columns: 64))
        }
        results.append(try gemv(type: .q8_0, rows: 1536, columns: 576))
        results.append(try gemv(type: .q8_0, rows: 576, columns: 1536))
        results.append(try gemv(type: .q8_0, rows: 49_152, columns: 576))
        for style in [RopeStyle.norm, .neox] {
            results.append(try rope(style: style, heads: 9, headDimension: 64, rotatedFeatures: 64, position: 1234, base: 100_000))
            results.append(try rope(style: style, heads: 3, headDimension: 128, rotatedFeatures: 64, position: 7))
        }
        results.append(try kvAppend(layers: 3, heads: 3, headDimension: 64, capacity: 70, layer: 2, position: 41))
        for visible in [1, 17, 300] {
            results.append(try attention(layers: 2, kvHeads: 3, queryHeads: 9, headDimension: 64, capacity: 512, layer: 1, visible: visible))
        }
        results.append(try swiglu(count: 1536))
        results.append(try addResidual(count: 576))
        results.append(try embedRow(type: .q4_0, rows: 100, columns: 576, token: 37))
        results.append(try gemv(type: .q4_0, rows: 576, columns: 576, offset: 96))
        results.append(try gemv(type: .q6_K, rows: 1536, columns: 512))
        results.append(try gemvExperts(type: .q4_0, experts: 4, rowsPerExpert: 64, columns: 128, slot: 2))
        results.append(try moeRouterTopK(expertCount: 64, usedCount: 8))
        results.append(try moeRouterTopK(expertCount: 4, usedCount: 2, renormalize: true, scale: 3))
        for type in [GGMLType.f32, .f16, .bf16, .q8_0] {
            results.append(try gemvExperts(type: type, experts: 4, rowsPerExpert: 64, columns: 128, slot: 2))
        }
        results.append(try moeCombine(usedCount: 3, count: 576))
        return results
    }

    // MARK: Helpers

    private func gammaBytes(_ values: [Float]) -> [UInt8] {
        values.flatMap { value -> [UInt8] in
            let bits = value.bitPattern
            return [UInt8(truncatingIfNeeded: bits), UInt8(truncatingIfNeeded: bits >> 8),
                    UInt8(truncatingIfNeeded: bits >> 16), UInt8(truncatingIfNeeded: bits >> 24)]
        }
    }

    /// A row size that must exist: the columns are a whole number of blocks.
    private func required(_ value: Int?) throws -> Int {
        guard let value else { throw MetalError.invalidArgument("the number of columns is not a whole number of blocks of this format") }
        return value
    }
}
