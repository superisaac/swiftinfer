// ScratchPlan: every activation buffer of a decode step, sized once from the model's shape (course P041).
//
// Nothing is allocated while a token is generated. The plan lists the vectors that live between kernels, and `ScratchBuffers`
// allocates them at start-up. A buffer that is read by one kernel while it is written by the next would be a bug, so each
// kernel here reads and writes different buffers, except where the kernel is documented to work in place (RoPE, the residual add).
//
//     x          the residual stream                       [embedding]
//     xn         the normalized stream (norm output)       [embedding]
//     q, k, v    the projections of the attention input    [queryWidth], [keyValueWidth], [keyValueWidth]
//     attended   the attention output, before the output projection   [queryWidth]
//     projected  the output of the attention or feed-forward projection back to the stream   [embedding]
//     gate, up   the feed-forward projections              [feedForward]
//     hidden     silu(gate) * up                           [feedForward]
//     logits     the result                                [vocabulary]
//     cosines, sines   RoPE's angles for this position, from the CPU   [rotatedFeatures / 2]

import Foundation
import Metal

public struct ScratchPlan: Equatable {
    public let embedding: Int
    public let queryWidth: Int
    public let keyValueWidth: Int
    public let feedForward: Int
    public let vocabulary: Int
    public let ropePairs: Int

    public init(config: ModelConfig, vocabulary: Int) {
        embedding = config.embeddingLength
        queryWidth = config.queryWidth
        keyValueWidth = config.keyValueWidth
        feedForward = config.feedForwardLength
        self.vocabulary = vocabulary
        ropePairs = config.ropeDimensionCount / 2
    }

    /// Floats of every buffer, in the order of the table above.
    var floatCounts: [Int] {
        [embedding, embedding, queryWidth, keyValueWidth, keyValueWidth, queryWidth, embedding,
         feedForward, feedForward, feedForward, vocabulary, ropePairs, ropePairs]
    }

    public var totalBytes: Int { floatCounts.reduce(0, +) * MemoryLayout<Float>.stride }
}

public struct ScratchBuffers {
    public let plan: ScratchPlan
    public let x, xn, q, k, v, attended, projected, gate, up, hidden, logits, cosines, sines: MTLBuffer

    public init(plan: ScratchPlan, context: MetalContext) throws {
        self.plan = plan
        func make(_ count: Int) throws -> MTLBuffer { try context.makeBuffer(length: max(count, 1) * MemoryLayout<Float>.stride) }
        x = try make(plan.embedding)
        xn = try make(plan.embedding)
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
    }
}
