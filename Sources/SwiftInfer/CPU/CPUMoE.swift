// The mixture-of-experts feed-forward on the CPU: the router, the top-k selection, and the selected experts (course: none;
// plan sections 4.4 and 7.7, adapted from P008 and P035).
//
// For the post-`ffn_norm` hidden vector x:
//
//     logits = Wrouter · x                          [n_expert]        F32 in the file
//     probs  = softmax(logits)                      over ALL experts  (Double inside, like the other CPU kernels)
//     top    = the n_expert_used largest probs     ties to the lowest expert id, which is this engine's deterministic rule
//     w      = probs[top]                           * expertWeightsScale when it is neither 0 nor 1
//     y_e    = Wdown[e] · (silu(Wgate[e] · x) * (Wup[e] · x))
//     out    = Σ w[k] · y_top[k]
//
// `olmoe` does not renormalize the top-k weights (llama.cpp passes `norm_w = false`), so `w` is not divided by its sum. The
// expert matrices are one 3-D tensor per role; expert e's slab is a 2-D view of it (TensorInfo.expertSlab, plan C2), and the
// GEMV reads it through the same path as a dense matrix.

import Foundation

/// One layer's routing decision for one token, for `--trace-moe` and the tests.
public struct MoERoute: Equatable, Sendable {
    public let layer: Int
    /// The token position this decision was made at.
    public let position: Int
    /// The selected experts, most likely first (ties: the lower id first).
    public let expertIDs: [Int]
    /// The weight of each selected expert, in the same order: its softmax probability times any scale.
    public let weights: [Float]
    /// The softmax over every expert, before selection. Its count is `expertCount`.
    public let probabilities: [Float]

    public init(layer: Int, position: Int = 0, expertIDs: [Int], weights: [Float], probabilities: [Float]) {
        self.layer = layer
        self.position = position
        self.expertIDs = expertIDs
        self.weights = weights
        self.probabilities = probabilities
    }
}

/// The routing half alone, so that a test can check the softmax and the tie rule without a model.
func cpuRoute(
    layer: Int, position: Int = 0, logits: [Float], usedCount: Int, renormalize: Bool, scale: Float
) throws -> MoERoute {
    guard usedCount >= 1, usedCount <= logits.count else {
        throw ModelError.invalidValue(key: "expert_used_count", value: String(usedCount), reason: "it must be between 1 and \(logits.count)")
    }
    guard logits.allSatisfy(\.isFinite) else {
        throw FormatError.nonFinite(what: "the router logits")
    }
    // Softmax in Double, as the CPU kernels sum in Double (D16). Subtract the maximum first (P009).
    let largest = logits.max() ?? 0
    var probabilities = [Double](repeating: 0, count: logits.count)
    var sum = 0.0
    for index in logits.indices {
        let value = exp(Double(logits[index] - largest))
        probabilities[index] = value
        sum += value
    }
    guard sum > 0, sum.isFinite else { throw FormatError.nonFinite(what: "the router softmax") }
    for index in probabilities.indices { probabilities[index] /= sum }

    // Top-k by (probability descending, id ascending), so that a tie is deterministic and the lower id goes first.
    let order = probabilities.indices.sorted {
        probabilities[$0] == probabilities[$1] ? $0 < $1 : probabilities[$0] > probabilities[$1]
    }
    let selected = Array(order.prefix(usedCount))
    var weights = selected.map { Float(probabilities[$0]) }
    if renormalize {
        let total = weights.reduce(0, +)
        let clamped = max(total, 6.103515625e-5)                 // llama.cpp's F16-minimum clamp
        weights = weights.map { $0 / clamped }
    }
    if scale != 0 && scale != 1 { weights = weights.map { $0 * scale } }
    return MoERoute(
        layer: layer, position: position, expertIDs: selected, weights: weights, probabilities: probabilities.map(Float.init))
}

/// The MoE feed-forward of one layer: `out = Σ w[k] · down[top[k]](silu(gate[top[k]] · x) * (up[top[k]] · x))`.
/// The residual add happens in the caller, like the dense path.
func cpuMixtureOfExperts(
    layer index: Int, position: Int, weights: LayerWeights, config: ModelConfig, file: GGUFFile, x: [Float]
) throws -> (output: [Float], route: MoERoute) {
    guard let moe = weights.moe else {
        throw ModelError.unexpectedTensor("a mixture-of-experts layer without expert tensors")
    }
    let logits = try cpuGEMV(moe.router, in: file, x: x)
    let route = try cpuRoute(
        layer: index, position: position, logits: logits, usedCount: config.expertUsedCount,
        renormalize: config.renormalizeExpertWeights, scale: config.expertWeightsScale)
    var output = [Float](repeating: 0, count: config.embeddingLength)
    for (slot, expert) in route.expertIDs.enumerated() {
        let gate = try cpuGEMV(moe.gateExperts.expertSlab(expert), in: file, x: x)
        let up = try cpuGEMV(moe.upExperts.expertSlab(expert), in: file, x: x)
        let activated = cpuSwiGLU(gate: gate, up: up)
        let expertOutput = try cpuGEMV(moe.downExperts.expertSlab(expert), in: file, x: activated)
        let weight = route.weights[slot]
        for feature in output.indices { output[feature] += weight * expertOutput[feature] }
    }
    return (output, route)
}
