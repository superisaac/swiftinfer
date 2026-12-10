// The small CPU kernels of a decoder block: RMSNorm, RoPE, softmax, SwiGLU, residual add.
//
// Course: P010 (RMSNorm, direct gamma), P015 (RoPE), P009 (stable softmax), P008 (SwiGLU), P011 (the residual stream stays
// Float32). Plan sections 7.5 and 12: a plain loop per kernel, and a Metal kernel's CPU oracle has the same name with a
// `cpu` prefix.
//
// One rule for precision, the same as `RowDecoding`: values are Float32 between kernels (plan D7), and sums and
// transcendental functions run in Double inside a kernel. The oracle is therefore more accurate than the Metal kernels that
// are measured against it (they sum in Float32), and "does the GPU agree with the CPU" is a question about the GPU's error.
//
// What llama.cpp does (the behavior these kernels must match; plan C6, C12):
//   RMSNorm   x * rsqrt(mean(x^2) + eps) * w, with the epsilon inside the square root
//   RoPE      the angle of pair i at position p is p * base^(-2i/n), n = the number of rotated features, and the features
//             that are not rotated are copied through. `norm` rotates (2i, 2i+1); `neox` rotates (i, i + n/2).
//   SwiGLU    silu(gate) * up, silu(x) = x / (1 + e^-x)

import Foundation

/// RMSNorm with a direct gamma (P010): `x_j / sqrt(mean(x^2) + epsilon) * weight_j`. The epsilon is added to the mean of the
/// squares, inside the root.
func cpuRMSNorm(_ x: [Float], weight: [Float], epsilon: Float) -> [Float] {
    precondition(x.count == weight.count && !x.isEmpty, "RMSNorm needs a weight as long as the vector")
    var sumOfSquares = 0.0
    for value in x { sumOfSquares += Double(value) * Double(value) }
    let scale = 1 / (sumOfSquares / Double(x.count) + Double(epsilon)).squareRoot()
    var result = [Float](repeating: 0, count: x.count)
    for index in x.indices { result[index] = Float(Double(x[index]) * scale * Double(weight[index])) }
    return result
}

/// The cosines and sines of the rotation angles at one position (P015): pair `i` turns by `position * base^(-2i/n)`.
/// A step computes them once and uses them for the query and the key of every layer.
struct RopeAngles {
    let cosines: [Double]
    let sines: [Double]
    /// The number of rotated features, `n`: twice the number of pairs.
    var rotatedFeatures: Int { 2 * cosines.count }

    init(position: Int, rotatedFeatures: Int, base: Double) {
        precondition(rotatedFeatures > 0 && rotatedFeatures % 2 == 0, "RoPE rotates pairs of features")
        var cosines: [Double] = []
        var sines: [Double] = []
        for pair in 0..<rotatedFeatures / 2 {
            let angle = Double(position) * pow(base, -2 * Double(pair) / Double(rotatedFeatures))
            cosines.append(cos(angle))
            sines.append(sin(angle))
        }
        self.cosines = cosines
        self.sines = sines
    }
}

/// Rotates the first `rotatedFeatures` features of every head of `x`, in place (P015). `x` holds `headCount` heads of
/// `headDimension` features one after another. Features after the rotated ones are left alone.
///
/// For a pair `(a, b)` and angle `t`, the result is `(a cos t - b sin t, a sin t + b cos t)`. `style` decides which two
/// features of a head form pair `i`: `(2i, 2i + 1)` for `.norm`, `(i, i + n/2)` for `.neox` (plan C6).
func cpuRope(_ x: inout [Float], angles: RopeAngles, headCount: Int, headDimension: Int, style: RopeStyle) {
    let rotated = angles.rotatedFeatures
    precondition(x.count == headCount * headDimension && rotated <= headDimension, "RoPE: the vector does not match the heads")
    for head in 0..<headCount {
        let start = head * headDimension
        for pair in 0..<rotated / 2 {
            let first: Int
            let second: Int
            switch style {
            case .norm: (first, second) = (start + 2 * pair, start + 2 * pair + 1)
            case .neox: (first, second) = (start + pair, start + pair + rotated / 2)
            }
            let a = Double(x[first])
            let b = Double(x[second])
            x[first] = Float(a * angles.cosines[pair] - b * angles.sines[pair])
            x[second] = Float(a * angles.sines[pair] + b * angles.cosines[pair])
        }
    }
}

/// Softmax with the maximum subtracted first (P009), so that `exp` never overflows: logits of 10000 and -10000 are fine.
func cpuSoftmax(_ x: [Double]) -> [Double] {
    guard let maximum = x.max() else { return [] }
    var result = x.map { exp($0 - maximum) }
    let total = result.reduce(0, +)
    for index in result.indices { result[index] /= total }
    return result
}

/// SwiGLU (P008): `silu(gate) * up`, with `silu(x) = x / (1 + e^-x)`.
func cpuSwiGLU(gate: [Float], up: [Float]) -> [Float] {
    precondition(gate.count == up.count, "SwiGLU needs a gate and an up vector of the same length")
    var result = [Float](repeating: 0, count: gate.count)
    for index in gate.indices {
        let g = Double(gate[index])
        result[index] = Float(g / (1 + exp(-g)) * Double(up[index]))
    }
    return result
}

/// The residual add (P011): Float32 with Float32 rounding, as the residual stream is Float32 throughout.
func cpuAdd(_ x: [Float], _ y: [Float]) -> [Float] {
    precondition(x.count == y.count, "a residual add needs vectors of the same length")
    var result = x
    for index in result.indices { result[index] += y[index] }
    return result
}
