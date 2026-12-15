// M5 tests, part 1: every Metal kernel against its CPU function and against values worked out by hand (verification layer 4).
//
// Two kinds of evidence, because each covers what the other cannot:
//   - random data, many shapes, against the CPU function of the same name (`KernelParity`): finds an indexing bug at a shape nobody
//     thought of (a row count that is not a multiple of four, a vector shorter than a simdgroup, a context of 129 positions);
//   - small inputs whose answers are worked out by hand: they do not depend on any CPU code, so a mistake that the kernel and its
//     CPU function share (the wrong scale in attention, an epsilon outside the root) cannot hide.
//
// The allowance for the random checks is a tenth of the standard 4e-5 + 8e-5 * |expected|. `swiftinfer check` measured the worst
// kernel at 1.0% of the standard allowance, so every check has about a tenfold margin, and a kernel that is off by one part in
// ten thousand does not pass. The kernels sum in Float32 and the oracle in Double, so the two differ in the last bits (C11).

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M5 · Metal kernels against their CPU functions")
struct MetalKernelTests {
    static let tight = CaptureTolerance(absolute: 4e-6, relative: 8e-6)

    private func parity(_ tolerance: CaptureTolerance = Self.tight) throws -> KernelParity {
        var parity = try KernelParity(context: try MetalContext())
        parity.tolerance = tolerance
        return parity
    }

    private func expectPass(_ result: ParityResult, sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(result.passed, "\(result.kernel), \(result.shape): the largest error \(result.difference.maxAbsoluteError) is \(result.difference.worstRatio) times the allowance at element \(result.difference.worstIndex) (\(result.difference.candidateAtWorst) against \(result.difference.referenceAtWorst))",
                sourceLocation: sourceLocation)
    }

    // MARK: The suite behind `swiftinfer check`

    @Test("the standard suite behind `swiftinfer check` passes with a tenth of the standard allowance, and covers every kernel of the model")
    func standardSuite() throws {
        let context = try MetalContext()
        var parity = try KernelParity(context: context)
        parity.tolerance = Self.tight
        let results = try parity.standardSuite()
        #expect(results.count == 84, "40 single-token checks and 44 batch checks")
        for result in results { expectPass(result) }
        let probes: Set<String> = ["add_one", "read_xor", "bump"]
        #expect(Set(results.map(\.kernel)) == Set(context.library.functionNames).subtracting(probes), "every kernel of the library is checked")
    }

    @Test("with no allowance at all the checks see the rounding difference between Float32 and Double: they are not vacuous")
    func zeroAllowance() throws {
        let strict = try parity(CaptureTolerance(absolute: 0, relative: 0))
        // Copies and one Float32 addition are exact.
        for result in [try strict.embedRow(type: .q8_0, rows: 10, columns: 96, token: 3),
                       try strict.kvAppend(layers: 2, heads: 2, headDimension: 8, capacity: 6, layer: 1, position: 4),
                       try strict.addResidual(count: 100)] {
            #expect(result.passed && result.difference.maxAbsoluteError == 0, "\(result.kernel)")
        }
        // Arithmetic is not: Float32 sums and a Float32 exp against Double ones differ in the last bits.
        for result in [try strict.gemv(type: .f32, rows: 64, columns: 576), try strict.rmsNorm(count: 576),
                       try strict.swiglu(count: 1536),
                       try strict.attention(layers: 1, kvHeads: 3, queryHeads: 9, headDimension: 64, capacity: 40, layer: 0, visible: 17)] {
            #expect(!result.passed && result.difference.maxAbsoluteError > 0, "\(result.kernel) should differ in the last bits")
        }
    }

    // MARK: embed_row

    @Test("embed_row decodes a row exactly, in every format, at any buffer offset, for the first and the last token")
    func embedExact() throws {
        let parity = try parity()
        for type in [GGMLType.f32, .f16, .bf16, .q8_0] {
            for columns in [32, 64, 288, 576, 1056] {
                for (rows, token, offset) in [(5, 0, 0), (5, 4, 32), (40, 17, 4128), (3, 2, 96)] {
                    let result = try parity.embedRow(type: type, rows: rows, columns: columns, token: token, offset: offset,
                                                     seed: UInt64(columns * 31 + token))
                    #expect(result.difference.maxAbsoluteError == 0, "\(result.kernel) \(result.shape)")
                }
            }
        }
        // The floating-point formats do not need a whole number of 32-weight blocks.
        for type in [GGMLType.f32, .f16, .bf16] {
            for columns in [1, 5, 33, 100] {
                let result = try parity.embedRow(type: type, rows: 4, columns: columns, token: 3, offset: 64)
                #expect(result.difference.maxAbsoluteError == 0, "\(result.kernel) \(result.shape)")
            }
        }
    }

    @Test("embed_row_q8_0 on a hand-built block: scale times quant, for each weight of the row")
    func embedHandComputed() throws {
        let gpu = try GPU()
        // Row 0 is a decoy (scale 100); row 1 is the one asked for: scale 0.25, quants -16...15, then scale -2, quants 3.
        var bytes = WeightBytes.q8Block(scale: 100, quants: [Int8](repeating: 1, count: 32)) + WeightBytes.q8Block(scale: 100, quants: [Int8](repeating: 1, count: 32))
        bytes += WeightBytes.q8Block(scale: 0.25, quants: (0..<32).map { Int8($0 - 16) })
        bytes += WeightBytes.q8Block(scale: -2, quants: [Int8](repeating: 3, count: 32))
        let row = try gpu.embedRow(.q8_0, rows: 2, columns: 64, bytes: bytes, token: 1, offset: 32)
        #expect(row == (0..<32).map { 0.25 * Float($0 - 16) } + [Float](repeating: -6, count: 32))
    }

    // MARK: rmsnorm

    @Test("rmsnorm: counts below, at and above the threads of a simdgroup and of the threadgroup, and three epsilons")
    func rmsNormShapes() throws {
        let parity = try parity()
        for count in [1, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 511, 1000, 1024, 4096, 4097] {
            for epsilon in [Float(1e-5), 1e-6, 0.1] {
                expectPass(try parity.rmsNorm(count: count, epsilon: epsilon, seed: UInt64(count)))
            }
        }
    }

    @Test("rmsnorm on values worked out by hand: the root of the mean of squares, gamma, and the epsilon inside the root")
    func rmsNormHandComputed() throws {
        let gpu = try GPU()
        // x = [3, 4]: the mean of the squares is 12.5, its root 3.5355339.
        let out = try gpu.rmsNorm([3, 4], gamma: [1, 2], epsilon: 0)
        let factor = 1 / 12.5.squareRoot()
        #expect(out.maxDifference(from: [Float(3 * factor), Float(8 * factor)]) < 1e-6, "\(out)")

        // Four ones with epsilon 1: the mean of the squares is 1 and 1 + epsilon = 2 goes inside the root, so the result is
        // 1 / sqrt(2). Outside the root it would be 0.5.
        let inside = try gpu.rmsNorm([1, 1, 1, 1], gamma: [1, 1, 1, 1], epsilon: 1)
        #expect(inside.maxDifference(from: [Float](repeating: Float(1 / 2.0.squareRoot()), count: 4)) < 1e-6, "\(inside)")

        // All zeros stay zero, not NaN, because of the epsilon.
        #expect(try gpu.rmsNorm([0, 0, 0], gamma: [1, 1, 1], epsilon: 1e-5) == [0, 0, 0])

        // A thousand ones: the sum of squares is 1000 whichever threads add it, so every element is 1 / sqrt(1 + epsilon).
        let many = try gpu.rmsNorm([Float](repeating: 1, count: 1000), gamma: [Float](repeating: 2, count: 1000), epsilon: 1e-5)
        let expected = Float(2 / (1 + 1e-5).squareRoot())
        #expect(many.allSatisfy { abs($0 - expected) < 1e-6 }, "\(many.prefix(3))")
    }

    // MARK: gemv

    @Test("gemv in the floating-point formats: every row count around the four rows of a threadgroup, ragged column counts")
    func gemvFloatShapes() throws {
        let parity = try parity()
        for type in [GGMLType.f32, .f16, .bf16] {
            for rows in [1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 130] {
                for columns in [1, 5, 31, 32, 33, 64, 100, 129, 576, 1000] {
                    expectPass(try parity.gemv(type: type, rows: rows, columns: columns, offset: 32, seed: UInt64(rows * 1000 + columns)))
                }
            }
        }
    }

    @Test("gemv_q8_0: row counts around a threadgroup, one to many blocks per row, buffer offsets")
    func gemvQ8Shapes() throws {
        let parity = try parity()
        for rows in [1, 2, 3, 4, 5, 7, 8, 9, 31, 33, 130] {
            for columns in [32, 64, 96, 160, 576, 1024, 1568] {
                expectPass(try parity.gemv(type: .q8_0, rows: rows, columns: columns, offset: [0, 32, 4128][rows % 3], seed: UInt64(rows * 1000 + columns)))
            }
        }
    }

    @Test("gemv_f32 on a matrix worked out by hand, and on 33 columns, where lane 0 takes two elements")
    func gemvHandComputedFloat() throws {
        let gpu = try GPU()
        // [1 0 0; 0 2 0; 1 1 1] * [3 4 5] = [3 8 12]
        let small = try gpu.gemv(.f32, rows: 3, columns: 3, bytes: QuantReference.f32Bytes([1, 0, 0, 0, 2, 0, 1, 1, 1]), x: [3, 4, 5])
        #expect(small == [3, 8, 12])
        // Five rows of 33 columns, row r filled with r + 1, times a vector of ones: 33 (r + 1). Element 32 belongs to lane 0 again.
        var matrix: [Float] = []
        for row in 0..<5 { matrix += [Float](repeating: Float(row + 1), count: 33) }
        let ragged = try gpu.gemv(.f32, rows: 5, columns: 33, bytes: QuantReference.f32Bytes(matrix), x: [Float](repeating: 1, count: 33))
        #expect(ragged == [33, 66, 99, 132, 165])
    }

    @Test("gemv_q8_0 on hand-built blocks: each block uses its own scale, and each lane its own quant")
    func gemvHandComputedQ8() throws {
        let gpu = try GPU()
        // Two blocks per row, three rows.
        //   row 0: scale 0.5 with quants 0...31, then scale 2 with quants all 1
        //   row 1: scale -1 with quants all -1, then scale 0.25 with quants alternating +4 and -4
        //   row 2: a zero scale with arbitrary quants
        var bytes = WeightBytes.q8Block(scale: 0.5, quants: (0..<32).map { Int8($0) }) + WeightBytes.q8Block(scale: 2, quants: [Int8](repeating: 1, count: 32))
        bytes += WeightBytes.q8Block(scale: -1, quants: [Int8](repeating: -1, count: 32))
        bytes += WeightBytes.q8Block(scale: 0.25, quants: (0..<32).map { $0 % 2 == 0 ? Int8(4) : Int8(-4) })
        bytes += WeightBytes.q8Block(scale: 0, quants: (0..<32).map { Int8($0 - 5) }) + WeightBytes.q8Block(scale: 0, quants: [Int8](repeating: 127, count: 32))

        // x = ones: row 0 = 0.5 * 496 + 2 * 32 = 312, row 1 = 32 + 0 = 32, row 2 = 0
        let ones = try gpu.gemv(.q8_0, rows: 3, columns: 64, bytes: bytes, x: [Float](repeating: 1, count: 64), offset: 64)
        #expect(ones == [312, 32, 0])

        // x = 1, 2, ..., 64: row 0 = 0.5 * sum(j * (j + 1), j < 32) + 2 * sum(1..64 minus 1..32) = 0.5 * 10912 + 2 * 1552 = 8560.
        // Row 1 = (-1)(-1) * sum(1..32) + 0.25 * sum of +4 and -4 alternately over 33...64 = 528 + 0.25 * (4 * 16 * -1) ... worked below.
        let ramp = (1...64).map(Float.init)
        let ramped = try gpu.gemv(.q8_0, rows: 3, columns: 64, bytes: bytes, x: ramp)
        // Row 1, second block: x runs 33...64, the quants alternate +4 (even j, x = 33, 35, ...) and -4: 4 * (sum of odd x) - 4 * (sum of even x)
        // over 33...64 = 4 * (33 + 35 + ... + 63) - 4 * (34 + 36 + ... + 64) = 4 * 768 - 4 * 784 = -64, times 0.25 = -16.
        // First block: scale -1, quants -1: sum of x over 1...32 = 528.
        #expect(ramped == [8560, 528 - 16, 0])
    }

    // MARK: rope

    @Test("rope_norm and rope_neox: heads, head sizes, partial rotary, positions and bases")
    func ropeShapes() throws {
        let parity = try parity()
        for style in [RopeStyle.norm, .neox] {
            for (heads, dimension, rotated) in [(1, 2, 2), (1, 8, 8), (2, 8, 4), (9, 64, 64), (3, 128, 64), (4, 256, 128), (2, 6, 6)] {
                for position in [0, 1, 2, 17, 1000, 4095] {
                    for base in [100.0, 10_000, 500_000] {
                        expectPass(try parity.rope(style: style, heads: heads, headDimension: dimension, rotatedFeatures: rotated,
                                                   position: position, base: base, seed: UInt64(position + dimension)))
                    }
                }
            }
        }
    }

    @Test("the two RoPE styles pair different features: worked out for one head of four features at position 1")
    func ropeStylesHandComputed() throws {
        let gpu = try GPU()
        // Pair 0 turns by 1 radian, pair 1 by 1 / sqrt(10000) = 0.01 radian. x = [1, 0, 0, 1].
        let c1 = Float(cos(1.0)), s1 = Float(sin(1.0)), c2 = Float(cos(0.01)), s2 = Float(sin(0.01))
        let x: [Float] = [1, 0, 0, 1]
        // norm: pairs (0, 1) and (2, 3): (1, 0) becomes (cos 1, sin 1); (0, 1) becomes (-sin 0.01, cos 0.01)
        let norm = try gpu.rope(x, style: .norm, heads: 1, headDimension: 4, rotated: 4, position: 1)
        #expect(norm.maxDifference(from: [c1, s1, -s2, c2]) < 1e-6, "\(norm)")
        // neox: pairs (0, 2) and (1, 3): (x0, x2) = (1, 0) becomes (cos 1, sin 1) at features 0 and 2; (x1, x3) = (0, 1) becomes (-sin 0.01, cos 0.01) at 1 and 3
        let neox = try gpu.rope(x, style: .neox, heads: 1, headDimension: 4, rotated: 4, position: 1)
        #expect(neox.maxDifference(from: [c1, -s2, s1, c2]) < 1e-6, "\(neox)")
        #expect(norm != neox)
    }

    @Test("rope at position 0 changes nothing, and features past the rotated ones are never touched")
    func ropeIdentityAndTail() throws {
        let gpu = try GPU()
        let x: [Float] = (0..<24).map { Float($0) * 0.5 - 3 }
        for style in [RopeStyle.norm, .neox] {
            #expect(try gpu.rope(x, style: style, heads: 3, headDimension: 8, rotated: 8, position: 0) == x, "position 0 is the identity")
            let partial = try gpu.rope(x, style: style, heads: 3, headDimension: 8, rotated: 4, position: 9)
            for head in 0..<3 {
                #expect(Array(partial[head * 8 + 4 ..< head * 8 + 8]) == Array(x[head * 8 + 4 ..< head * 8 + 8]), "the tail of head \(head) is untouched")
            }
            #expect(partial != x)
        }
    }

    // MARK: kv_append

    @Test("kv_append writes one position of one layer into exactly the slots the layout names, for keys and for values")
    func kvAppendSlots() throws {
        let parity = try parity()
        for (layers, heads, dimension, capacity) in [(1, 1, 8, 1), (3, 3, 64, 70), (2, 8, 16, 5), (4, 2, 128, 9), (1, 3, 64, 4096)] {
            for layer in Set([0, layers - 1]) {
                for position in Set([0, capacity / 2, capacity - 1]) {
                    let result = try parity.kvAppend(layers: layers, heads: heads, headDimension: dimension, capacity: capacity,
                                                     layer: layer, position: position, seed: UInt64(position + layer))
                    #expect(result.difference.maxAbsoluteError == 0, "\(result.shape)")
                }
            }
        }
    }

    @Test("both cache orders are checked: kv_append writes the slots each layout names, and attention gives the same answer (P024, M6)")
    func tokenMajorCache() throws {
        let parity = try parity()
        for style in KVLayoutStyle.allCases {
            for (heads, visible, capacity) in [(3, 17, 40), (1, 129, 200), (4, 1, 8)] {
                let appended = try parity.kvAppend(layers: 2, heads: heads, headDimension: 16, capacity: capacity,
                                                   layer: 1, position: 7, style: style)
                #expect(appended.difference.maxAbsoluteError == 0, "\(style) \(appended.shape)")
                expectPass(try parity.attention(layers: 2, kvHeads: heads, queryHeads: heads * 2, headDimension: 16,
                                                capacity: capacity, layer: 1, visible: visible, style: style))
            }
        }
        // The same logical cache in either order must give the same answer, and it must be the one worked out by hand:
        // q . k0 = 2 and q . k1 = 0, scaled by 1/sqrt(4) = 1/2, so the scores are 1 and 0 and the weights e/(e+1) and 1/(e+1).
        let gpu = try GPU()
        let keys: [[[Float]]] = [[[1, 2, 3, 4], [0, 1, 0, 0]]]
        let values: [[[Float]]] = [[[10, 20, 30, 40], [1, 2, 3, 4]]]
        let query: [Float] = [2, 0, 0, 0]
        let head = try gpu.attention(query: query, keys: keys, values: values, queryHeads: 1, style: .headMajor)
        let token = try gpu.attention(query: query, keys: keys, values: values, queryHeads: 1, style: .tokenMajor)
        let weight = exp(1.0) / (exp(1.0) + 1)
        let expected = (0..<4).map { Float(weight * Double(values[0][0][$0]) + (1 - weight) * Double(values[0][1][$0])) }
        #expect(head.maxDifference(from: expected) < 1e-5, "\(head)")
        #expect(token.maxDifference(from: expected) < 1e-5, "\(token)")
        #expect(head.maxDifference(from: token) < 1e-6, "the order changes addresses, not results")
    }

    // MARK: attention

    @Test("attention_decode: grouped heads, head sizes of 8 to 256, and contexts around a simdgroup and a threadgroup, up to 4096")
    func attentionShapes() throws {
        let parity = try parity()
        let shapes: [(kvHeads: Int, queryHeads: Int, dimension: Int, visible: Int, capacity: Int)] = [
            (1, 1, 8, 1, 4), (1, 1, 8, 2, 4), (1, 8, 16, 31, 64), (2, 8, 16, 32, 64), (3, 9, 64, 33, 64), (4, 4, 64, 127, 200),
            (3, 9, 64, 128, 200), (3, 9, 64, 129, 200), (1, 2, 128, 255, 300), (8, 8, 128, 257, 300), (2, 4, 32, 1000, 1024),
            (3, 9, 64, 4095, 4096), (1, 2, 64, 4096, 4096), (1, 2, 256, 100, 128), (2, 6, 4, 10, 10),
        ]
        for shape in shapes {
            expectPass(try parity.attention(layers: 2, kvHeads: shape.kvHeads, queryHeads: shape.queryHeads, headDimension: shape.dimension,
                                            capacity: shape.capacity, layer: 1, visible: shape.visible, seed: UInt64(shape.visible)))
        }
    }

    @Test("C13 · with one visible position the softmax weight is exactly 1, so each query head returns the value of its own KV head")
    func attentionGroupMapping() throws {
        let gpu = try GPU()
        // 4 query heads on 2 KV heads of 4 features: query heads 0 and 1 read KV head 0, heads 2 and 3 read KV head 1.
        let keys: [[[Float]]] = [[[1, 2, 3, 4]], [[4, 3, 2, 1]]]
        let values: [[[Float]]] = [[[11, 12, 13, 14]], [[21, 22, 23, 24]]]
        let out = try gpu.attention(query: (0..<16).map { Float($0) * 0.1 }, keys: keys, values: values, queryHeads: 4)
        #expect(out == [11, 12, 13, 14, 11, 12, 13, 14, 21, 22, 23, 24, 21, 22, 23, 24])
    }

    @Test("attention scales the scores by 1 / sqrt(head dimension): worked out for two positions")
    func attentionScaleHandComputed() throws {
        let gpu = try GPU()
        // Head dimension 4, so the scale is 0.5. q = [8, 0, 0, 0]; k0 = [1, 0, 0, 0] scores 4, k1 = 0 scores 0.
        // Weights: e^4 / (e^4 + 1) and 1 / (e^4 + 1). Without the scale the first weight would be 0.9997, with 1/d it would be 0.881.
        let out = try gpu.attention(
            query: [8, 0, 0, 0], keys: [[[1, 0, 0, 0], [0, 0, 0, 0]]], values: [[[1, 0, 0, 0], [0, 1, 0, 0]]], queryHeads: 1)
        let first = exp(4.0) / (exp(4.0) + 1)
        #expect(out.maxDifference(from: [Float(first), Float(1 - first), 0, 0]) < 1e-6, "\(out)")
    }

    @Test("attention is numerically stable: scores of 800 do not overflow, and equal scores average the values")
    func attentionStable() throws {
        let gpu = try GPU()
        let ones = [Float](repeating: 1, count: 64)
        let first = (0..<64).map { Float($0) }
        let second = (0..<64).map { Float(100 - $0) }
        // q . k = 100 * 64 = 6400, times 1 / sqrt(64) = 800 for both positions: exp(800) overflows unless the maximum is subtracted.
        let equal = try gpu.attention(query: ones.map { $0 * 100 }, keys: [[ones, ones]], values: [[first, second]], queryHeads: 1)
        #expect(equal.allSatisfy { $0.isFinite })
        #expect(equal.maxDifference(from: zip(first, second).map { ($0 + $1) / 2 }) < 1e-5, "equal scores: the mean of the two values")
        // Position 1's key is orthogonal to the query: scores 800 and 0, so the output is the first value.
        let zero = [Float](repeating: 0, count: 64)
        let dominated = try gpu.attention(query: ones.map { $0 * 100 }, keys: [[ones, zero]], values: [[first, second]], queryHeads: 1)
        #expect(dominated.maxDifference(from: first) < 1e-4, "a score 800 higher takes everything")
    }

    @Test("attention finds the largest score whichever thread holds it: 800 at one of 300 positions and 0 at all the others",
          arguments: [0, 5, 31, 32, 33, 64, 95, 96, 100, 127, 128, 130, 255, 299])
    func attentionLargestFromAnyThread(position: Int) throws {
        let gpu = try GPU()
        let dimension = 64, visible = 300
        let ones = [Float](repeating: 1, count: dimension)
        let zero = [Float](repeating: 0, count: dimension)
        // q . k = 100 * 64 = 6400, times 1 / sqrt(64) = 800 at `position`; every other key is orthogonal to the query and scores 0.
        // Position p is scored by thread p % 128, so these positions cover lane 0 and other lanes of every one of the four simdgroups.
        // exp(800) overflows Float32 unless the reduction hands the largest score of the whole threadgroup to every thread, and a
        // reduction that misses a simdgroup, or a lane, misses the 800 for some of these positions.
        let keys = [(0..<visible).map { $0 == position ? ones : zero }]
        let values = [(0..<visible).map { p in (0..<dimension).map { Float(p) + Float($0) / 100 } }]
        let out = try gpu.attention(query: ones.map { $0 * 100 }, keys: keys, values: values, queryHeads: 1)
        #expect(out.allSatisfy { $0.isFinite }, "\(out.prefix(4))")
        #expect(out.maxDifference(from: values[0][position]) < 1e-3, "the output is the value of position \(position): \(out.prefix(4))")
    }

    @Test("attention is stable when every score is very negative: the largest score is found, not assumed to be zero")
    func attentionAllScoresNegative() throws {
        let gpu = try GPU()
        let ones = [Float](repeating: 1, count: 64)
        // q . k = -100 * 64 = -6400, times 1 / sqrt(64) = -800 at every position: exp(-800) underflows to 0 unless the largest score
        // (-800, not 0) is subtracted, and then the sum is 0 and the answer NaN. Equal scores average the values.
        let values = (0..<3).map { p in (0..<64).map { Float(10 * p + $0) } }
        let out = try gpu.attention(query: ones.map { $0 * -100 }, keys: [[ones, ones, ones]], values: [values], queryHeads: 1)
        #expect(out.allSatisfy { $0.isFinite }, "\(out.prefix(4))")
        let mean = (0..<64).map { (values[0][$0] + values[1][$0] + values[2][$0]) / 3 }
        #expect(out.maxDifference(from: mean) < 1e-4, "\(out.prefix(4))")
    }

    @Test("attention reads only the visible positions: the layer asked for, and nothing past them")
    func attentionReadsOnlyWhatIsVisible() throws {
        // `KernelParity.attention` fills the positions past `visible` with 1e4 in the GPU cache only and every layer with different
        // data, so reading a neighbor layer or a later position changes the answer by far more than the allowance.
        let parity = try parity()
        for layer in 0..<3 {
            expectPass(try parity.attention(layers: 3, kvHeads: 2, queryHeads: 4, headDimension: 16, capacity: 64, layer: layer, visible: 20, seed: UInt64(layer)))
        }
    }

    // MARK: swiglu, add_residual

    @Test("swiglu on values worked out by hand, including a gate so negative that e^-g overflows Float32")
    func swigluHandComputed() throws {
        let gpu = try GPU()
        let gate: [Float] = [0, 1, -1, 2, -1000, 100]
        let up: [Float] = [5, 2, 3, 0.5, 4, 0.25]
        let out = try gpu.swiglu(gate: gate, up: up)
        // silu(g) = g / (1 + e^-g): 0, 0.7310586, -0.2689414, 1.7615942, about -0 (no NaN), about 100
        let expected = zip(gate, up).map { g, u -> Float in
            let g = Double(g)
            return Float(g / (1 + exp(-g)) * Double(u))
        }
        #expect(out.allSatisfy { $0.isFinite }, "\(out)")
        #expect(out.maxDifference(from: expected) < 1e-5, "\(out) against \(expected)")
        #expect(out[0] == 0)
    }

    @Test("swiglu and add_residual: counts around a threadgroup, and the residual is updated in place")
    func elementwiseShapes() throws {
        let parity = try parity()
        for count in [1, 2, 31, 32, 33, 255, 256, 257, 576, 1536, 4097] {
            expectPass(try parity.swiglu(count: count, seed: UInt64(count)))
            let residual = try parity.addResidual(count: count, seed: UInt64(count))
            #expect(residual.difference.maxAbsoluteError == 0, "add_residual \(count)")
        }
    }

    // MARK: Errors

    @Test("a format with no kernel is a typed error that names the format, and so is a row that is not whole blocks")
    func typedErrors() throws {
        let gpu = try GPU()
        let encoder = try StepEncoder(context: gpu.context)
        let x = try gpu.buffer([Float](repeating: 0, count: 64))
        let y = try gpu.zeros(2)

        let q4k = try gpu.weight([UInt8](repeating: 0, count: 2 * 2 * 144), type: .q4_K, rows: 2, columns: 256)
        do {
            try encoder.gemv(q4k, x: x, into: y)
            Issue.record("a Q4_K matrix has no kernel yet")
        } catch let error as MetalError {
            guard case .unsupported(let reason) = error else { Issue.record("wrong error: \(error)"); return }
            #expect(reason.contains("Q4_K") && reason.contains("Q5_K"), "\(reason)")
        }
        do {
            try encoder.embedRow(q4k, token: 0, into: x)
            Issue.record("a Q4_K table has no kernel yet")
        } catch let error as MetalError {
            guard case .unsupported = error else { Issue.record("wrong error: \(error)"); return }
        }

        let ragged = try gpu.weight([UInt8](repeating: 0, count: 2 * 34), type: .q8_0, rows: 1, columns: 33)
        do {
            try encoder.gemv(ragged, x: x, into: y)
            Issue.record("33 columns are not a whole number of Q8_0 blocks")
        } catch let error as MetalError {
            guard case .invalidArgument = error else { Issue.record("wrong error: \(error)"); return }
        }
    }

    @Test("every format that has a kernel says so, and no other does")
    func kernelSupport() {
        let supported = GGMLType.allCases.filter(\.hasGPUKernel)
        #expect(Set(supported) == [.f32, .f16, .bf16, .q8_0, .q4_0, .q6_K])
        #expect(GGMLType.q4_K.hasGPUKernel == false)
    }

    @Test("the GPU time of a step that was cut into several command buffers is the sum of them, not the time of the last one")
    func gpuTimeAccumulates() throws {
        let gpu = try GPU()
        // The first command buffer holds one dispatch over tens of megabytes (some 0.3 ms on the GPU); the second holds a single element.
        let count = 8_000_000
        let x = try gpu.zeros(count)
        let y = try gpu.zeros(count)
        let single = try gpu.zeros(1)
        let encoder = try StepEncoder(context: gpu.context, capture: { _, _ in })
        #expect(encoder.gpuSeconds == 0, "nothing has run yet")
        encoder.addResidual(x, y, count: count)
        try encoder.checkpoint("first", x, count: 1)
        let afterFirst = encoder.gpuSeconds
        #expect(afterFirst > 0 && gpu.context.commandBuffersCommitted == 1, "\(afterFirst)")
        encoder.addResidual(single, single, count: 1)
        try encoder.finish()
        #expect(gpu.context.commandBuffersCommitted == 2)
        #expect(encoder.gpuSeconds > afterFirst, "the second command buffer adds its time to the first: \(encoder.gpuSeconds) after \(afterFirst)")
    }
}
