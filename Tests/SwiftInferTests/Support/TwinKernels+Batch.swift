// The validation twins of the batch kernels (M13; plan 7.8 "Validation gate" and 7.12). Same mechanism as TwinKernels.swift.
//
// Five kernels get a twin of their own: the two that have no bounds guard (`rmsnorm_batch`, `attention_batch`), and the three whose
// grid has a second dimension that the single-token kernels have not (`gather_rows`, `gemv_q8_0_batch` with its tile of vectors, and
// `gemv_q8_0_experts_batch` with its pair index). Every other batch kernel is a sibling (`TwinCases.siblings`): its guard is the text
// of a twinned kernel's, and its second grid dimension is exact (`dispatchThreads` with the batch as the height).

import Foundation
import Metal
@testable import SwiftInfer

extension TwinCases {
    /// UInt32 values as the bytes of a buffer, little-endian.
    private static func words(_ values: [UInt32]) -> [UInt8] {
        values.flatMap { value in (0..<4).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) } }
    }

    static let batchCases: [TwinCase] = [rmsNormBatchCase, gatherRowsCase, gemvBatchCase, expertsBatchCase, attentionBatchCase]

    // Two rows of 4,608 features. The kernel has no guard to cut and trusts `count`, so the out-of-bounds launch says the rows are
    // `extra` features longer than they are: the first row reads and writes `extra` past its end, which is inside the buffers, and the
    // second starts late and ends `2 * extra` past the end of all three.
    private static let rmsNormBatchCase = TwinCase(kernel: "rmsnorm_batch", stores: true, removesGuard: false, run: { launch in
        let n = size, rows = 2
        let x = try launch.floats(gaussian(rows * n, seed: 51), name: "x", overshoot: 2 * overshootBytes)
        let weight = try launch.floats(gaussian(n, seed: 52).map { 1 + 0.1 * $0 }, name: "weight", overshoot: overshootBytes)
        let out = try launch.floats([Float](repeating: 0, count: rows * n), name: "out", overshoot: 2 * overshootBytes, watch: true)
        let count = UInt32(n + (launch.outOfBounds ? extra : 0))
        try launch.run([.buffer(x), .buffer(weight), .buffer(out), .count(count), .scalar(1e-5)], .groups(rows, threadsPerGroup: 256))
        return out.read(Float.self, count: rows * n)
    }, expected: {
        let n = size, rows = 2
        let x: [Double] = gaussian(rows * n, seed: 51).map(Double.init)
        let weight: [Double] = gaussian(n, seed: 52).map { 1 + 0.1 * Double($0) }
        var result: [Float] = []
        for row in 0..<rows {
            let line = Array(x[row * n ..< (row + 1) * n])
            let meanSquare: Double = line.reduce(0) { $0 + $1 * $1 } / Double(n)
            let scale = 1 / (meanSquare + 1e-5).squareRoot()
            for i in 0..<n { result.append(Float(line[i] * scale * weight[i])) }
        }
        return result
    })

    // Three chosen rows of a four-row source, 4,608 features wide. The out-of-bounds launch has `extra` more threads per row: the
    // first chosen row is the source's last, so its extra reads go past the source, and the last output row's extra stores go past
    // the output.
    private static let gatherRowsCase = TwinCase(kernel: "gather_rows", stores: true, removesGuard: true, run: { launch in
        let width = size, sourceRows = 4
        let chosen: [UInt32] = [3, 0, 2]
        let source = try launch.floats(gaussian(sourceRows * width, seed: 53), name: "source", overshoot: overshootBytes)
        let rows = try launch.bytes(words(chosen), name: "rows")
        let out = try launch.floats([Float](repeating: 0, count: chosen.count * width), name: "out", overshoot: overshootBytes, watch: true)
        let threads = width + (launch.outOfBounds ? extra : 0)
        try launch.run([.buffer(source), .buffer(out), .buffer(rows), .count(UInt32(width))],
                       .threads(width: threads, height: chosen.count, group: threads256))
        return out.read(Float.self, count: chosen.count * width)
    }, expected: {
        let width = size
        let source = gaussian(4 * width, seed: 53)
        return [3, 0, 2].flatMap { (row: Int) -> [Float] in Array(source[row * width ..< (row + 1) * width]) }
    })

    // 4,088 rows are a whole number of threadgroups (a batch's rows are `[vector][rows]`, so a twin that computed a row past the
    // end would overwrite the next vector's first rows, and the in-bounds launch must not do that). The out-of-bounds launch adds one
    // threadgroup: four rows that do not exist, which the real kernel's guard stops and the twin computes and stores. Ten vectors are
    // a tile of eight and a tile of two, so the second tile is ragged too. (4,088, not 4,096: a buffer whose size is a whole number of
    // 16 KiB pages has no slack after its end, and a twin refuses to go out of bounds from one.)
    private static let gemvBatchCase = TwinCase(kernel: "gemv_q8_0_batch", stores: true, removesGuard: true, run: { launch in
        let rows = 4088, columns = 64, batch = 10
        let weights = try launch.bytes(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 54)).bytes, name: "weights",
                                       overshoot: 4 * 2 * 34)
        let x = try launch.floats(gaussian(batch * columns, seed: 55), name: "x")
        let y = try launch.floats([Float](repeating: 0, count: batch * rows), name: "y", overshoot: 16, watch: true)
        let groups = rows / 4 + (launch.outOfBounds ? 1 : 0)
        try launch.run([.buffer(weights), .buffer(x), .buffer(y), .count(UInt32(rows)), .count(UInt32(columns)), .count(UInt32(batch))],
                       .groups2D(width: groups, height: (batch + 7) / 8, threadsPerGroup: 128))
        return y.read(Float.self, count: batch * rows)
    }, expected: {
        let rows = 4088, columns = 64, batch = 10
        let w: [Double] = QuantReference.decodeQ8_0(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 54)).bytes)
        let x = gaussian(batch * columns, seed: 55)
        var result: [Float] = []
        for b in 0..<batch {
            for r in 0..<rows {
                var total = 0.0
                for c in 0..<columns { total += w[r * columns + c] * Double(x[b * columns + c]) }
                result.append(Float(total))
            }
        }
        return result
    })

    // The expert GEMV of six (item, expert) pairs of a 4,088-row tensor, all of expert 0, with the pair as the second grid dimension.
    // As for gemv_q8_0_batch, the out-of-bounds launch adds one threadgroup of four rows that do not exist.
    private static let expertsBatchCase = TwinCase(kernel: "gemv_q8_0_experts_batch", stores: true, removesGuard: true, run: { launch in
        let rows = 4088, columns = 32, used = 2, batch = 3
        let pairs = used * batch
        let weights = try launch.bytes(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 56)).bytes, name: "weights", overshoot: 4 * 34)
        let ids = try launch.bytes([UInt8](repeating: 0, count: 64), name: "ids")
        let x = try launch.floats(gaussian(batch * columns, seed: 57), name: "x")
        let y = try launch.floats([Float](repeating: 0, count: pairs * rows), name: "y", overshoot: 16, watch: true)
        let groups = rows / 4 + (launch.outOfBounds ? 1 : 0)
        try launch.run([.buffer(weights), .buffer(x), .buffer(y), .count(UInt32(rows)), .count(UInt32(columns)), .buffer(ids),
                        .count(UInt32(used)), .long(UInt64(34 * rows)), .count(UInt32(columns)), .count(0)],
                       .groups2D(width: groups, height: pairs, threadsPerGroup: 128))
        return y.read(Float.self, count: pairs * rows)
    }, expected: {
        let rows = 4088, columns = 32, used = 2, batch = 3
        let w: [Double] = QuantReference.decodeQ8_0(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 56)).bytes)
        let x = gaussian(batch * columns, seed: 57)
        var result: [Float] = []
        for pair in 0..<batch * used {
            let item = pair / used
            for r in 0..<rows {
                var total = 0.0
                for c in 0..<columns { total += w[r * columns + c] * Double(x[item * columns + c]) }
                result.append(Float(total))
            }
        }
        return result
    })

    // Two KV heads of 64 features and 40 cached positions, two items in slot 0. Item 0 sees the whole cache; the out-of-bounds launch
    // puts it at position 59, so the second head reads 20 positions past the end of the keys and of the values. Item 1 stays at
    // position 10 in both launches.
    private static let attentionBatchCase = TwinCase(kernel: "attention_batch", stores: false, removesGuard: false, run: { launch in
        let heads = 2, dimension = 64, capacity = 40, batch = 2
        let elements = heads * capacity * dimension
        let query = try launch.floats(gaussian(batch * heads * dimension, seed: 58), name: "query")
        let keys = try launch.floats(gaussian(elements, seed: 59), name: "keys", overshoot: 20 * dimension * 4)
        let values = try launch.floats(gaussian(elements, seed: 60), name: "values", overshoot: 20 * dimension * 4)
        let out = try launch.floats([Float](repeating: 0, count: batch * heads * dimension), name: "out")
        let last = capacity - 1 + (launch.outOfBounds ? 20 : 0)
        let items = try launch.bytes(words([0, 0, UInt32(last), 0, 0, 0, 10, 0]), name: "items")
        try launch.run([.buffer(query), .buffer(keys), .buffer(values), .buffer(out), .buffer(items), .count(UInt32(dimension)),
                        .count(UInt32(heads)), .count(1), .count(0), .scalar(0.125), .long(UInt64(elements)), .long(UInt64(elements)),
                        .count(UInt32(capacity * dimension)), .count(UInt32(dimension))],
                       .groups2D(width: heads, height: batch, threadsPerGroup: 128,
                                 threadgroupMemory: StepEncoder.attentionScoreBytes(visible: last + 1)))
        return out.read(Float.self, count: batch * heads * dimension)
    }, expected: {
        let heads = 2, dimension = 64, capacity = 40, batch = 2
        let elements = heads * capacity * dimension
        let query: [Double] = gaussian(batch * heads * dimension, seed: 58).map(Double.init)
        let keys: [Double] = gaussian(elements, seed: 59).map(Double.init)
        let values: [Double] = gaussian(elements, seed: 60).map(Double.init)
        var out = [Float](repeating: 0, count: batch * heads * dimension)
        for (item, visible) in [capacity, 11].enumerated() {
            for head in 0..<heads {
                let base = head * capacity * dimension
                let row = (item * heads + head) * dimension
                var scores: [Double] = (0..<visible).map { p in
                    var dot = 0.0
                    for d in 0..<dimension { dot += query[row + d] * keys[base + p * dimension + d] }
                    return 0.125 * dot
                }
                let largest = scores.max() ?? 0
                scores = scores.map { Foundation.exp($0 - largest) }
                let total = scores.reduce(0, +)
                for feature in 0..<dimension {
                    var weighted = 0.0
                    for p in 0..<visible { weighted += scores[p] * values[base + p * dimension + feature] }
                    out[row + feature] = Float(weighted / total)
                }
            }
        }
        return out
    })
}
