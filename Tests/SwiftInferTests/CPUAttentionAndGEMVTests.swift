// M4 tests, part 2: the matrix-vector product and cached attention.
//
// GEMV is checked against rows decoded by the test-side decoders (QuantReference), which share no code with the library, and
// for independence from the number of threads. Attention is checked against a hand-worked example and the GQA head mapping.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · GEMV and attention")
struct CPUAttentionAndGEMVTests {
    // MARK: GEMV

    /// A one-tensor file whose weights are known: `rows` rows of `columns` random values in `type`.
    private static func matrixFile(
        type: GGMLType, columns: Int, rows: Int, seed: UInt64
    ) throws -> (file: GGUFFile, tensor: TensorInfo, decoded: [[Double]]) {
        var random = SplitMix64(seed: seed)
        let values = random.gaussianVector(count: columns * rows)
        var spec = TensorSpec("w", dims: [UInt64(columns), UInt64(rows)], type: type)
        let flat: [Double]
        switch type {
        case .f32: spec.data = QuantReference.f32Bytes(values); flat = values.map(Double.init)
        case .f16: spec.data = QuantReference.f16Bytes(values); flat = values.map { Double(Float16($0)) }
        case .bf16:
            spec.data = QuantReference.bf16Bytes(values)
            flat = values.map { Double(Float(bitPattern: $0.bitPattern & 0xFFFF_0000)) }
        case .q8_0:
            let encoded = QuantReference.encodeQ8_0(values)
            spec.data = encoded.bytes
            flat = QuantReference.decodeQ8_0(encoded.bytes)
        case .q4_0:
            let encoded = QuantReference.encodeQ4_0(values)
            spec.data = encoded.bytes
            flat = QuantReference.decodeQ4_0(encoded.bytes)
        default: preconditionFailure("not a type of this test")
        }
        var builder = GGUFBuilder()
        builder.metadata = [.value("general.architecture", .string("test"))]
        builder.tensors = [spec]
        let file = try TestFiles.parse(builder.build().bytes)
        let tensor = try #require(file.tensor(named: "w"))
        let decoded = (0..<rows).map { Array(flat[$0 * columns ..< ($0 + 1) * columns]) }
        return (file, tensor, decoded)
    }

    @Test("GEMV equals the rows decoded by the test-side decoders, times the vector, for all five formats",
          arguments: [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0])
    func gemvAgreesWithDecodedRows(type: GGMLType) throws {
        let (file, tensor, decoded) = try Self.matrixFile(type: type, columns: 96, rows: 37, seed: 3)
        var random = SplitMix64(seed: 4)
        let x = random.gaussianVector(count: 96)
        let result = try cpuGEMV(tensor, in: file, x: x)
        #expect(result.count == 37)
        for (row, values) in decoded.enumerated() {
            let expected = zip(values, x).reduce(0.0) { $0 + $1.0 * Double($1.1) }
            #expect(abs(Double(result[row]) - expected) <= 1e-5 * max(1, abs(expected)), "\(type.name) row \(row)")
        }
    }

    @Test("the result of a GEMV does not depend on how many threads share the rows (bit for bit)")
    func gemvIsIndependentOfWorkerCount() throws {
        let (file, tensor, _) = try Self.matrixFile(type: .q8_0, columns: 128, rows: 53, seed: 5)
        var random = SplitMix64(seed: 6)
        let x = random.gaussianVector(count: 128)
        let single = try cpuGEMV(tensor, in: file, x: x, workers: 1)
        for workers in [2, 3, 7, 12, 53, 200] {
            #expect(try cpuGEMV(tensor, in: file, x: x, workers: workers) == single, "\(workers) workers")
        }
        #expect(try cpuGEMV(tensor, in: file, x: x) == single, "the default number of workers")
    }

    @Test("a vector of the wrong length, or a format with no decoder, is an error and not a wrong answer")
    func gemvErrors() throws {
        let (file, tensor, _) = try Self.matrixFile(type: .q8_0, columns: 64, rows: 4, seed: 7)
        // Too short, too long and empty. A vector that is too long would be multiplied by the first columns only, and its tail
        // would be ignored without a word.
        for length in [0, 1, 63, 65, 128] {
            #expect(throws: FormatError.lengthMismatch(what: "the vector", expected: 64, actual: length), "a vector of \(length)") {
                try cpuGEMV(tensor, in: file, x: [Float](repeating: 0, count: length))
            }
        }
        // A q5_0 tensor parses (its size is known) but has no CPU decoder.
        var spec = TensorSpec("w", dims: [32, 2], type: .q5_0)
        spec.data = nil
        var builder = GGUFBuilder()
        builder.metadata = [.value("general.architecture", .string("test"))]
        builder.tensors = [spec]
        let other = try TestFiles.parse(builder.build().bytes)
        let q5 = try #require(other.tensor(named: "w"))
        #expect(throws: FormatError.unsupported(.q5_0)) { try cpuGEMV(q5, in: other, x: [Float](repeating: 0, count: 32)) }
    }

    // MARK: Attention

    private static func cache(layers: Int = 1, kvHeads: Int, dimension: Int, capacity: Int) throws -> CPUKVCache {
        CPUKVCache(layout: try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: dimension, capacity: capacity))
    }

    @Test("P023 · one head, two cached positions: the output is the softmax-weighted mix of the values (worked by hand)")
    func attentionWorkedExample() throws {
        // K0 = [1, 0], K1 = [0, 1], V0 = [10, 0], V1 = [0, 20], q = [2, 0], scale 1/sqrt(2).
        // Scores 2/sqrt(2) = 1.4142 and 0; weights 0.80443 and 0.19557; output [8.04430, 3.91141].
        var cache = try Self.cache(kvHeads: 1, dimension: 2, capacity: 4)
        try cache.append(layer: 0, position: 0, key: [1, 0], value: [10, 0])
        try cache.append(layer: 0, position: 1, key: [0, 1], value: [0, 20])
        let output = cpuAttention(query: [2, 0], cache: cache, layer: 0, visible: 2, queryHeadCount: 1)
        #expect(abs(Double(output[0]) - 8.04429682506957) < 1e-5)
        #expect(abs(Double(output[1]) - 3.9114063498608624) < 1e-5)
    }

    @Test("append, then attend: with one cached position the token attends to itself and the output is its own value")
    func attentionSeesItself() throws {
        var cache = try Self.cache(kvHeads: 1, dimension: 2, capacity: 4)
        try cache.append(layer: 0, position: 0, key: [3, -1], value: [7, 8])
        // Softmax over one score is 1, whatever the score is.
        #expect(cpuAttention(query: [100, 100], cache: cache, layer: 0, visible: 1, queryHeadCount: 1) == [7, 8])
    }

    @Test("positions beyond `visible` are not read, even when they are in the cache (rollback leaves stale values behind)")
    func attentionIgnoresPositionsBeyondVisible() throws {
        var cache = try Self.cache(kvHeads: 1, dimension: 2, capacity: 4)
        try cache.append(layer: 0, position: 0, key: [1, 0], value: [1, 2])
        try cache.append(layer: 0, position: 1, key: [1, 0], value: [100, 200])
        #expect(cpuAttention(query: [1, 0], cache: cache, layer: 0, visible: 1, queryHeadCount: 1) == [1, 2])
    }

    @Test("C13 · grouped-query attention: query heads 0 and 1 read KV head 0, query heads 2 and 3 read KV head 1")
    func attentionGroupMapping() throws {
        // 4 query heads, 2 KV heads, group size 2. One cached position: KV head 0 holds value [1, 1], KV head 1 holds [2, 2].
        var cache = try Self.cache(kvHeads: 2, dimension: 2, capacity: 2)
        try cache.append(layer: 0, position: 0, key: [0, 0, 0, 0], value: [1, 1, 2, 2])
        let output = cpuAttention(query: [Float](repeating: 1, count: 8), cache: cache, layer: 0, visible: 1, queryHeadCount: 4)
        #expect(output == [1, 1, 1, 1, 2, 2, 2, 2])
    }

    @Test("with as many KV heads as query heads (plain multi-head attention) every head reads its own")
    func attentionMultiHead() throws {
        var cache = try Self.cache(kvHeads: 3, dimension: 2, capacity: 2)
        try cache.append(layer: 0, position: 0, key: [0, 0, 0, 0, 0, 0], value: [1, 1, 2, 2, 3, 3])
        let output = cpuAttention(query: [Float](repeating: 1, count: 6), cache: cache, layer: 0, visible: 1, queryHeadCount: 3)
        #expect(output == [1, 1, 2, 2, 3, 3])
    }

    @Test("the layers of a cache are independent: attention in layer 1 does not see the values of layer 0")
    func attentionLayersAreIsolated() throws {
        var cache = try Self.cache(layers: 2, kvHeads: 1, dimension: 2, capacity: 2)
        try cache.append(layer: 0, position: 0, key: [0, 0], value: [1, 1])
        try cache.append(layer: 1, position: 0, key: [0, 0], value: [9, 9])
        #expect(cpuAttention(query: [1, 1], cache: cache, layer: 0, visible: 1, queryHeadCount: 1) == [1, 1])
        #expect(cpuAttention(query: [1, 1], cache: cache, layer: 1, visible: 1, queryHeadCount: 1) == [9, 9])
    }
}
