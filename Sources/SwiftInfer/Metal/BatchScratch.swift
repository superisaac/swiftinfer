// BatchScratch: the activation buffers of a batched step, one row per item (M13; plan 7.12; course P041 and P045).
//
// The same list as `ScratchPlan`, with every vector multiplied into a matrix of `rows` rows, `rows` being the most tokens that one
// step takes (`MetalModel.maxBatch`). Allocated once, when the first batch runs; nothing is allocated while tokens are generated.
//
//     items       the batch as the kernels read it (`BatchItemRecord`, 16 bytes each)
//     logitRows   which rows of the batch want logits (UInt32), in order
//     x, xn, ...  as in ScratchPlan, `rows` rows each
//     gathered    the rows of `x` that want logits, packed       [rows][embedding]
//     normed      their final norm                               [rows][embedding]
//     logits      the output matrix applied to them              [rows][vocabulary]
//     cosines, sines   RoPE's angles, one row per item           [rows][ropePairs]
//
// A mixture-of-experts model adds the router's logits, the ids and weights of every layer and item (`[layer][row][used]`, UInt32 and
// Float), and one row per (item, used expert) pair for the gate, up, hidden and output vectors of the experts.

import Foundation
import Metal

struct BatchScratch {
    let plan: ScratchPlan
    /// How many items one step takes.
    let rows: Int
    let items, logitRows: MTLBuffer
    let x, xn, qn, kn, q, k, v, attended, projected, gate, up, hidden, gathered, normed, logits, cosines, sines: MTLBuffer
    /// MoE only: empty for a dense model.
    let routerLogits, expertIDs, expertWeights, expertGate, expertUp, expertHidden, expertOutput: MTLBuffer?

    init(plan: ScratchPlan, rows: Int, context: MetalContext) throws {
        precondition(rows >= 1, "a batch has at least one row")
        self.plan = plan
        self.rows = rows
        func make(_ count: Int) throws -> MTLBuffer { try context.makeBuffer(length: max(count, 1) * MemoryLayout<Float>.stride) }
        items = try context.makeBuffer(length: rows * MemoryLayout<BatchItemRecord>.stride)
        logitRows = try context.makeBuffer(length: rows * MemoryLayout<UInt32>.stride)
        x = try make(rows * plan.embedding)
        xn = try make(rows * plan.embedding)
        qn = try make(rows * plan.queryWidth)
        kn = try make(rows * plan.keyValueWidth)
        q = try make(rows * plan.queryWidth)
        k = try make(rows * plan.keyValueWidth)
        v = try make(rows * plan.keyValueWidth)
        attended = try make(rows * plan.queryWidth)
        projected = try make(rows * plan.embedding)
        gate = try make(rows * plan.feedForward)
        up = try make(rows * plan.feedForward)
        hidden = try make(rows * plan.feedForward)
        gathered = try make(rows * plan.embedding)
        normed = try make(rows * plan.embedding)
        logits = try make(rows * plan.vocabulary)
        cosines = try make(rows * plan.ropePairs)
        sines = try make(rows * plan.ropePairs)
        if plan.experts > 0 {
            let pairs = rows * plan.expertsUsed
            routerLogits = try make(rows * plan.experts)
            expertIDs = try context.makeBuffer(length: max(plan.layerCount * pairs, 1) * MemoryLayout<UInt32>.stride)
            expertWeights = try make(plan.layerCount * pairs)
            expertGate = try make(pairs * plan.expertFeedForward)
            expertUp = try make(pairs * plan.expertFeedForward)
            expertHidden = try make(pairs * plan.expertFeedForward)
            expertOutput = try make(pairs * plan.embedding)
        } else {
            routerLogits = nil
            expertIDs = nil
            expertWeights = nil
            expertGate = nil
            expertUp = nil
            expertHidden = nil
            expertOutput = nil
        }
    }

    /// Bytes of every buffer, for the start-up report and the tests.
    var totalBytes: Int {
        [items, logitRows, x, xn, qn, kn, q, k, v, attended, projected, gate, up, hidden, gathered, normed, logits, cosines, sines]
            .map(\.length).reduce(0, +)
            + [routerLogits, expertIDs, expertWeights, expertGate, expertUp, expertHidden, expertOutput].compactMap { $0?.length }.reduce(0, +)
    }

    /// The byte offset of `layer`'s block in the router's id and weight buffers: `rows * used` four-byte entries per layer.
    func routeOffset(layer: Int) -> Int {
        layer * rows * plan.expertsUsed * MemoryLayout<UInt32>.stride
    }
}
