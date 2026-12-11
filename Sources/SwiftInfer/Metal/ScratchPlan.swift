// ScratchPlan: every activation buffer of a decode step, sized once from the model's shape (course P041).
//
// Nothing is allocated while a token is generated. The plan lists the vectors that live between kernels, and `ScratchBuffers`
// allocates them at start-up. A buffer that is read by one kernel while it is written by the next would be a bug, so each
// kernel here reads and writes different buffers, except where the kernel is documented to work in place (RoPE, the residual add).
//
//     x          the residual stream                       [embedding]
//     xn         the normalized stream (norm output)       [embedding]
//     qn, kn     the QK-normed query and key (plan C7)     [queryWidth], [keyValueWidth]
//     q, k, v    the projections of the attention input    [queryWidth], [keyValueWidth], [keyValueWidth]
//     attended   the attention output, before the output projection   [queryWidth]
//     projected  the output of the attention or feed-forward projection back to the stream   [embedding]
//     gate, up   the feed-forward projections              [feedForward]
//     hidden     silu(gate) * up                           [feedForward]
//     logits     the result                                [vocabulary]
//     cosines, sines   RoPE's angles for this position, from the CPU   [rotatedFeatures / 2]
//
// A mixture-of-experts model adds the router logits and, per used expert, its hidden vector and its output; the expert ids and
// weights are kept per layer (UInt32 and Float), so `--trace-moe` can read every layer's decision after the one command buffer
// has completed, with no CPU round trip inside the step.

import Foundation
import Metal

public struct ScratchPlan: Equatable {
    public let embedding: Int
    public let queryWidth: Int
    public let keyValueWidth: Int
    public let feedForward: Int
    public let vocabulary: Int
    public let ropePairs: Int
    public let experts: Int
    public let expertsUsed: Int
    public let expertFeedForward: Int
    public let layerCount: Int

    public init(config: ModelConfig, vocabulary: Int) {
        embedding = config.embeddingLength
        queryWidth = config.queryWidth
        keyValueWidth = config.keyValueWidth
        feedForward = config.feedForwardLength
        self.vocabulary = vocabulary
        ropePairs = config.ropeDimensionCount / 2
        experts = config.expertCount
        expertsUsed = config.expertUsedCount
        expertFeedForward = config.expertFeedForwardLength
        layerCount = config.blockCount
    }

    /// UInt32 elements for the expert ids: one slot per layer and used expert.
    public var identifierCount: Int { layerCount * expertsUsed }

    /// Floats of every buffer, in the order of the table above (then the MoE buffers, when there are experts).
    var floatCounts: [Int] {
        var counts = [embedding, embedding, queryWidth, keyValueWidth, queryWidth, keyValueWidth, keyValueWidth, queryWidth, embedding,
                      feedForward, feedForward, feedForward, vocabulary, ropePairs, ropePairs]
        if experts > 0 {
            counts += [experts, identifierCount, expertsUsed * expertFeedForward, expertsUsed * embedding]
        }
        return counts
    }

    public var totalBytes: Int {
        floatCounts.reduce(0, +) * MemoryLayout<Float>.stride + identifierCount * MemoryLayout<UInt32>.stride
    }
}

public struct ScratchBuffers {
    public let plan: ScratchPlan
    public let x, xn, qn, kn, q, k, v, attended, projected, gate, up, hidden, logits, cosines, sines: MTLBuffer
    /// MoE only: the router's logits, the ids and weights of every layer, and one buffer per used expert's hidden vector and
    /// output. Empty for a dense model.
    public let routerLogits: MTLBuffer?
    public let expertIDs: MTLBuffer?
    public let expertWeights: MTLBuffer?
    public let expertHidden: MTLBuffer?
    public let expertOutput: MTLBuffer?

    public init(plan: ScratchPlan, context: MetalContext) throws {
        self.plan = plan
        func make(_ count: Int) throws -> MTLBuffer { try context.makeBuffer(length: max(count, 1) * MemoryLayout<Float>.stride) }
        x = try make(plan.embedding)
        xn = try make(plan.embedding)
        qn = try make(plan.queryWidth)
        kn = try make(plan.keyValueWidth)
        q = try make(plan.queryWidth)
        k = try make(plan.keyValueWidth)
        v = try make(plan.keyValueWidth)
        attended = try make(plan.queryWidth)
        projected = try make(plan.embedding)
        gate = try make(plan.feedForward)
        up = try make(plan.feedForward)
        hidden = try make(plan.feedForward)
        logits = try make(plan.vocabulary)
        cosines = try make(plan.ropePairs)
        sines = try make(plan.ropePairs)
        if plan.experts > 0 {
            routerLogits = try make(plan.experts)
            let ids = try context.makeBuffer(length: max(plan.identifierCount, 1) * MemoryLayout<UInt32>.stride)
            let weights = try make(plan.identifierCount)
            expertIDs = ids
            expertWeights = weights
            expertHidden = try make(plan.expertsUsed * plan.expertFeedForward)
            expertOutput = try make(plan.expertsUsed * plan.embedding)
        } else {
            routerLogits = nil
            expertIDs = nil
            expertWeights = nil
            expertHidden = nil
            expertOutput = nil
        }
    }
}
