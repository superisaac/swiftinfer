// M4 tests, part 1: the small CPU kernels, against values worked out by hand.
//
// The numbers below were computed with an independent Python script (not with this library) from the formulas of the course
// lessons: P010 RMSNorm, P015 RoPE (the lesson's own worked example), P009 softmax, P008 SwiGLU. Each convention of the plan
// that a kernel implements is named in the test: C6 (RoPE pairing), C12 (RMSNorm).

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · CPU kernels")
struct CPUKernelTests {
    private func expectClose(_ actual: [Float], _ expected: [Double], tolerance: Double = 1e-6, _ label: String = "") {
        #expect(actual.count == expected.count, "\(label) length")
        for (index, (a, e)) in zip(actual, expected).enumerated() {
            #expect(abs(Double(a) - e) <= tolerance, "\(label) element \(index): \(a) against \(e)")
        }
    }

    // MARK: RMSNorm (C12)

    @Test("C12 · RMSNorm of [3, 4] with gamma 1 is [0.8485, 1.1314] (P035's worked values)")
    func rmsNormWorkedExample() {
        expectClose(cpuRMSNorm([3, 4], weight: [1, 1], epsilon: 0), [0.848528137423857, 1.131370849898476])
    }

    @Test("C12 · the weight is a direct gamma: it multiplies, it is not added to 1")
    func rmsNormDirectGamma() {
        expectClose(cpuRMSNorm([3, 4], weight: [2, 0.5], epsilon: 0), [2 * 0.848528137423857, 0.5 * 1.131370849898476])
        // A gamma of 0 silences a feature; a "1 + gamma" convention would pass it through.
        expectClose(cpuRMSNorm([3, 4], weight: [0, 1], epsilon: 0), [0, 1.131370849898476])
    }

    @Test("C12 · the epsilon is added to the mean of the squares, inside the square root")
    func rmsNormEpsilonInsideTheRoot() {
        // x = [0.001, 0.001]: mean of squares 1e-6. With epsilon 1 inside the root the scale is 1/sqrt(1.000001), so the
        // output stays close to x. An epsilon added after the root would give a scale of 1/(0.001 + 1), about the same here,
        // so use a case that separates them: epsilon 0.5 with x = [1, 1] gives 1/sqrt(1.5) inside and 1/(1 + 0.5) outside.
        let inside = cpuRMSNorm([1, 1], weight: [1, 1], epsilon: 0.5)
        expectClose(inside, [1 / 1.5.squareRoot(), 1 / 1.5.squareRoot()])
        #expect(abs(Double(inside[0]) - 1 / 1.5) > 0.1, "a scale of 1/(rms + eps) would be 0.667, not 0.816")
    }

    @Test("RMSNorm of a zero vector is zero, not NaN: the epsilon is what keeps the division finite")
    func rmsNormOfZero() {
        #expect(cpuRMSNorm([0, 0, 0], weight: [1, 2, 3], epsilon: 1e-5) == [0, 0, 0])
    }

    // MARK: RoPE (C6)

    /// P015's worked example: R = 4 rotated features, base 100, position 1, x = [1, 0, 0, 2, 9, 10].
    private static let ropeInput: [Float] = [1, 0, 0, 2, 9, 10]

    @Test("C6 · adjacent pairs (llama's NORM): P015's worked example, the two unrotated features pass through")
    func ropeAdjacentPairs() {
        var x = Self.ropeInput
        cpuRope(&x, angles: RopeAngles(position: 1, rotatedFeatures: 4, base: 100), headCount: 1, headDimension: 6, style: .norm)
        expectClose(x, [0.5403023058681398, 0.8414709848078965, -0.1996668332936563, 1.9900083305560516, 9, 10])
        #expect(x[4] == 9 && x[5] == 10, "features after the rotated ones are copied unchanged")
    }

    @Test("C6 · pairs offset by half the rotary width (NEOX, used by olmoe and qwen): the same angles on other pairs")
    func ropeHalves() {
        var x = Self.ropeInput
        cpuRope(&x, angles: RopeAngles(position: 1, rotatedFeatures: 4, base: 100), headCount: 1, headDimension: 6, style: .neox)
        // Pairs are (x0, x2) with angle 1 and (x1, x3) with angle 0.1: the numbers of the adjacent case, in other places.
        expectClose(x, [0.5403023058681398, -0.1996668332936563, 0.8414709848078965, 1.9900083305560516, 9, 10])
    }

    @Test("C6 · the two pairings give different results on the same input, so a model trained with one cannot run with the other")
    func ropeStylesDiffer() {
        var adjacent = Self.ropeInput, halves = Self.ropeInput
        let angles = RopeAngles(position: 1, rotatedFeatures: 4, base: 100)
        cpuRope(&adjacent, angles: angles, headCount: 1, headDimension: 6, style: .norm)
        cpuRope(&halves, angles: angles, headCount: 1, headDimension: 6, style: .neox)
        #expect(adjacent != halves)
    }

    @Test("RoPE at position 0 changes nothing (every angle is 0), for both pairings")
    func ropeAtPositionZero() {
        for style in [RopeStyle.norm, .neox] {
            var x = (0..<16).map { Float($0) - 5 }
            let original = x
            cpuRope(&x, angles: RopeAngles(position: 0, rotatedFeatures: 8, base: 10_000), headCount: 2, headDimension: 8, style: style)
            #expect(x == original, "\(style)")
        }
    }

    @Test("RoPE rotates every head the same way, and leaves the features beyond the rotary width alone (partial rotary)")
    func ropeHeadsAndPartialRotary() {
        // Two heads of 6 features, only the first 4 of each rotate. Equal heads in give equal heads out.
        var x = Self.ropeInput + Self.ropeInput
        cpuRope(&x, angles: RopeAngles(position: 3, rotatedFeatures: 4, base: 100), headCount: 2, headDimension: 6, style: .norm)
        #expect(Array(x[0..<6]) == Array(x[6..<12]))
        #expect(Array(x[4..<6]) == [9, 10] && Array(x[10..<12]) == [9, 10])
        #expect(Array(x[0..<4]) != Array(Self.ropeInput[0..<4]))
    }

    @Test("RoPE preserves the length of every pair, and the dot product of a rotated query and key depends only on the distance")
    func ropeIsARotationAndRelative() {
        var random = SplitMix64(seed: 11)
        let query = random.gaussianVector(count: 16), key = random.gaussianVector(count: 16)
        for style in [RopeStyle.norm, .neox] {
            func rotated(_ vector: [Float], at position: Int) -> [Float] {
                var copy = vector
                cpuRope(&copy, angles: RopeAngles(position: position, rotatedFeatures: 16, base: 10_000), headCount: 1, headDimension: 16, style: style)
                return copy
            }
            func dot(_ a: [Float], _ b: [Float]) -> Double { zip(a, b).reduce(0) { $0 + Double($1.0) * Double($1.1) } }
            // A rotation keeps the norm of the whole vector.
            #expect(abs(dot(rotated(query, at: 37), rotated(query, at: 37)) - dot(query, query)) < 1e-4, "\(style): norm")
            // q at m, k at n: the product depends on m - n only.
            let reference = dot(rotated(query, at: 5), rotated(key, at: 3))
            for (m, n) in [(7, 5), (12, 10), (102, 100)] {
                #expect(abs(dot(rotated(query, at: m), rotated(key, at: n)) - reference) < 2e-3, "\(style): (\(m), \(n))")
            }
            #expect(abs(dot(rotated(query, at: 9), rotated(key, at: 3)) - reference) > 1e-3, "\(style): a different distance differs")
        }
    }

    // MARK: Softmax, SwiGLU, residual

    @Test("softmax of [2, 1, 0] is [0.6652, 0.2447, 0.0900] (P038's worked example)")
    func softmaxWorkedExample() {
        let result = cpuSoftmax([2, 1, 0])
        for (a, e) in zip(result, [0.6652409557748218, 0.24472847105479764, 0.09003057317038046]) { #expect(abs(a - e) < 1e-12) }
        #expect(abs(result.reduce(0, +) - 1) < 1e-15)
    }

    @Test("softmax stays finite for logits of 10000 and -10000, because the maximum is subtracted first (P009)")
    func softmaxIsStable() {
        let result = cpuSoftmax([10_000, 0, -10_000])
        #expect(result == [1, 0, 0])
        #expect(cpuSoftmax([1_000, 1_000]) == [0.5, 0.5])
        #expect(cpuSoftmax([]) == [])
    }

    @Test("SwiGLU is silu(gate) * up: silu(0) = 0, silu(1) = 0.7311, silu(-1) = -0.2689")
    func swiGLU() {
        expectClose(cpuSwiGLU(gate: [0, 1, -1], up: [5, 2, 3]), [0, 1.4621171572600098, -0.8068242641099853])
    }

    @Test("the residual add is elementwise")
    func residualAdd() {
        #expect(cpuAdd([1, 2, 3], [10, 20, 30]) == [11, 22, 33])
    }
}
