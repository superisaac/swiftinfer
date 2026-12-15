// MetalModel as a batch backend: many tokens of many sequences in ONE forward pass (M13; plan 7.12, decision D18; course P045).
//
// `stepBatch` takes a list of `BatchItem`s (slot, token, position, wantsLogits) and runs them through the layers together. Each
// activation is a matrix of one row per item, every kernel is one dispatch for all the rows, and every weight matrix is read once
// per tile of `StepEncoder.gemvBatchMax` rows instead of once per token. A step therefore costs
//
//     1 + 16 * layers + 3     dispatches for a dense model, whatever the size of the batch
//
// (the embedding; the 16 of each block; the gather of the rows that want logits, the final norm and the output matrix). The single
// token step costs 1 + 16 * layers + 2, and `step` is still the baseline: the tests compare every row of every batch with it, bit
// for bit.
//
// A batch is one command buffer, as a single step is (decision D4). Slot lengths move only after it has completed, so a batch
// that fails on the GPU leaves every slot as it was, as the protocol promises.

import Foundation
import Metal

extension MetalModel: BatchDecoderBackend {
    public var slotCount: Int { cache.layout.slotCount }
    public var maxBatchSize: Int { maxBatch }

    public func cachedLength(slot: Int) throws -> Int {
        try cache.length(slot: slot)
    }

    public func truncateCache(slot: Int, to length: Int) throws {
        try cache.truncate(slot: slot, to: length)
    }

    /// The scratch buffers of the batch path, allocated on first use.
    func batchScratchBuffers() throws -> BatchScratch {
        if let batchScratch { return batchScratch }
        let made = try BatchScratch(plan: scratch.plan, rows: maxBatch, context: context)
        batchScratch = made
        return made
    }

    public func stepBatch(_ items: [BatchItem]) throws -> [[Float]] {
        let config = weights.config
        // Everything that can be checked is checked before the GPU is touched, as in `step`: the kernels trust their arguments.
        try BatchValidation.check(
            items, lengths: cache.lengths, capacity: cache.layout.capacity, vocabularySize: vocabularySize, maxBatchSize: maxBatch)
        let batch = items.count
        let wanting = items.indices.filter { items[$0].wantsLogits }
        let s = try batchScratchBuffers()
        let vocabulary = vocabularySize

        s.items.write(items.map { BatchItemRecord(token: UInt32($0.token), slot: UInt32($0.slot), position: UInt32($0.position)) })
        if !wanting.isEmpty { s.logitRows.write(wanting.map { UInt32($0) }) }
        // The angles of every item's position, in Double on the CPU and rounded once to Float, as `step` does for its one.
        var cosines: [Float] = []
        var sines: [Float] = []
        cosines.reserveCapacity(batch * s.plan.ropePairs)
        sines.reserveCapacity(batch * s.plan.ropePairs)
        for item in items {
            let angles = RopeAngles(position: item.position, rotatedFeatures: config.ropeDimensionCount, base: config.ropeFrequencyBase)
            cosines += angles.cosines.map(Float.init)
            sines += angles.sines.map(Float.init)
        }
        s.cosines.write(cosines)
        s.sines.write(sines)

        let start = DispatchTime.now().uptimeNanoseconds
        let encoder = try StepEncoder(context: context, kernels: kernels)
        let maxVisible = (items.map(\.position).max() ?? 0) + 1
        try encodeBatch(into: encoder, scratch: s, batch: batch, logitRows: wanting.count, maxVisible: maxVisible)
        let encoded = DispatchTime.now().uptimeNanoseconds
        try encoder.finish()
        let done = DispatchTime.now().uptimeNanoseconds

        // Only now, with the command buffer complete, do the slots grow.
        var added: [Int: Int] = [:]
        for item in items { added[item.slot, default: 0] += 1 }
        for (slot, count) in added { cache.commitAppend(slot: slot, count: count) }

        traceRoutes(items: items, scratch: s)
        lastDispatchCount = encoder.dispatchCount
        lastStepTiming = StepTiming(
            encodeSeconds: Double(encoded - start) / 1e9, gpuSeconds: encoder.gpuSeconds, waitSeconds: Double(done - encoded) / 1e9)

        guard !wanting.isEmpty else { return [] }
        let flat = s.logits.read(Float.self, count: wanting.count * vocabulary)
        return (0..<wanting.count).map { Array(flat[$0 * vocabulary ..< ($0 + 1) * vocabulary]) }
    }

    /// `--trace-moe`: each item's route at each layer, read after the command buffer has completed. Items in batch order, layers
    /// in order within an item, as the CPU batch model reports them.
    private func traceRoutes(items: [BatchItem], scratch s: BatchScratch) {
        guard let onMoE, weights.config.isMoE, let idsBuffer = s.expertIDs, let weightsBuffer = s.expertWeights else { return }
        let used = weights.config.expertUsedCount
        var perLayer: [(ids: [UInt32], weights: [Float])] = []
        for layer in 0..<layers.count {
            let offset = s.routeOffset(layer: layer)
            perLayer.append((idsBuffer.read(UInt32.self, count: items.count * used, byteOffset: offset),
                             weightsBuffer.read(Float.self, count: items.count * used, byteOffset: offset)))
        }
        for (row, item) in items.enumerated() {
            for layer in 0..<layers.count {
                let range = row * used ..< (row + 1) * used
                onMoE(MoERoute(layer: layer, position: item.position, expertIDs: perLayer[layer].ids[range].map(Int.init),
                               weights: Array(perLayer[layer].weights[range]), probabilities: []))
            }
        }
    }

    // MARK: One batched step, as dispatches

    /// The forward pass of `batch` items. Row `r` of every buffer is item `r`; the rows that want logits are gathered after the last
    /// layer, so the final norm and the output matrix run for those rows alone (none at all for a prefill chunk that is not the last).
    private func encodeBatch(into encoder: StepEncoder, scratch b: BatchScratch, batch n: Int, logitRows: Int, maxVisible: Int) throws {
        let config = weights.config
        let embeddingWidth = config.embeddingLength
        let epsilon = config.rmsEpsilon
        let pairs = config.ropeDimensionCount / 2

        try encoder.embedRows(embedding, items: b.items, batch: n, into: b.x)

        for (index, layer) in layers.enumerated() {
            // Attention
            encoder.rmsNormRows(b.x, weight: layer.attentionNorm, into: b.xn, rows: n, epsilon: epsilon)
            try encoder.gemvBatch(layer.query, x: b.xn, into: b.q, batch: n)
            try encoder.gemvBatch(layer.key, x: b.xn, into: b.k, batch: n)
            try encoder.gemvBatch(layer.value, x: b.xn, into: b.v, batch: n)
            var queryBuffer = b.q
            var keyBuffer = b.k
            if let queryNorm = layer.queryNorm, let keyNorm = layer.keyNorm {
                encoder.rmsNormRows(b.q, weight: queryNorm, into: b.qn, rows: n, epsilon: epsilon)
                encoder.rmsNormRows(b.k, weight: keyNorm, into: b.kn, rows: n, epsilon: epsilon)
                queryBuffer = b.qn
                keyBuffer = b.kn
            }
            encoder.ropeBatch(queryBuffer, cosines: b.cosines, sines: b.sines, headCount: config.headCount,
                              headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle, batch: n)
            encoder.ropeBatch(keyBuffer, cosines: b.cosines, sines: b.sines, headCount: config.headCountKV,
                              headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle, batch: n)
            encoder.kvAppendBatch(key: keyBuffer, value: b.v, items: b.items, cache: cache, layer: index, batch: n)
            encoder.attentionBatch(query: queryBuffer, cache: cache, items: b.items, layer: index, maxVisible: maxVisible,
                                   queryHeadCount: config.headCount, batch: n, into: b.attended)
            try encoder.gemvBatch(layer.output, x: b.attended, into: b.projected, batch: n)
            encoder.addResidual(b.x, b.projected, count: n * embeddingWidth)

            // Feed-forward
            encoder.rmsNormRows(b.x, weight: layer.feedForwardNorm, into: b.xn, rows: n, epsilon: epsilon)
            if let dense = layer.dense {
                try encoder.gemvBatch(dense.gate, x: b.xn, into: b.gate, batch: n)
                try encoder.gemvBatch(dense.up, x: b.xn, into: b.up, batch: n)
                encoder.swiglu(gate: b.gate, up: b.up, into: b.hidden, count: n * config.feedForwardLength)
                try encoder.gemvBatch(dense.down, x: b.hidden, into: b.projected, batch: n)
            } else {
                try encodeExperts(into: encoder, scratch: b, layer: layer, index: index, batch: n)
            }
            encoder.addResidual(b.x, b.projected, count: n * embeddingWidth)
        }

        guard logitRows > 0 else { return }
        encoder.gatherRows(b.x, sourceRows: n, rows: b.logitRows, count: logitRows, width: embeddingWidth, into: b.gathered)
        encoder.rmsNormRows(b.gathered, weight: outputNorm, into: b.normed, rows: logitRows, epsilon: epsilon)
        try encoder.gemvBatch(head, x: b.normed, into: b.logits, batch: logitRows)
    }

    /// The mixture-of-experts feed-forward of one layer for the whole batch, into `projected`: one router dispatch, one dispatch for
    /// the gate projections of every (item, expert) pair, one for the up projections, one SwiGLU, one for the down projections and
    /// one combine, where the single-token step dispatches per expert.
    private func encodeExperts(into encoder: StepEncoder, scratch b: BatchScratch, layer: BoundLayer, index: Int, batch n: Int) throws {
        guard let router = layer.router, let gateExperts = layer.gateExperts, let upExperts = layer.upExperts,
              let downExperts = layer.downExperts else {
            throw MetalError.commandFailed("the layer has neither a dense nor a mixture-of-experts feed-forward")
        }
        guard let routerLogits = b.routerLogits, let idsBuffer = b.expertIDs, let weightsBuffer = b.expertWeights,
              let expertGate = b.expertGate, let expertUp = b.expertUp, let expertHidden = b.expertHidden,
              let expertOutput = b.expertOutput else {
            throw MetalError.commandFailed("the mixture-of-experts scratch buffers are missing")
        }
        let config = weights.config
        let used = config.expertUsedCount
        let width = config.expertFeedForwardLength
        let embeddingWidth = config.embeddingLength
        let routeOffset = b.routeOffset(layer: index)

        try encoder.gemvBatch(router, x: b.xn, into: routerLogits, batch: n)
        encoder.moeRouterTopKBatch(
            logits: routerLogits, ids: idsBuffer, idsOffset: routeOffset, weights: weightsBuffer, weightsOffset: routeOffset,
            expertCount: config.expertCount, usedCount: used, renormalize: config.renormalizeExpertWeights,
            scale: config.expertWeightsScale, batch: n)
        func slabBytes(_ weight: WeightBinding, rowsPerExpert: Int) throws -> Int {
            guard let rowBytes = weight.type.rowByteCount(columns: weight.columns) else {
                throw MetalError.invalidArgument("\(weight.columns) columns is not a whole number of \(weight.type.name) blocks")
            }
            return rowBytes * rowsPerExpert
        }
        // Gate and up read the item's normalized vector for each of its experts; down reads the pair's own hidden vector.
        try encoder.gemvExpertsBatch(
            gateExperts, x: b.xn, into: expertGate, ids: idsBuffer, idsOffset: routeOffset, used: used,
            itemStride: embeddingWidth, slotStride: 0, slabBytes: try slabBytes(gateExperts, rowsPerExpert: width),
            rowsPerExpert: width, batch: n)
        try encoder.gemvExpertsBatch(
            upExperts, x: b.xn, into: expertUp, ids: idsBuffer, idsOffset: routeOffset, used: used,
            itemStride: embeddingWidth, slotStride: 0, slabBytes: try slabBytes(upExperts, rowsPerExpert: width),
            rowsPerExpert: width, batch: n)
        encoder.swiglu(gate: expertGate, up: expertUp, into: expertHidden, count: n * used * width)
        try encoder.gemvExpertsBatch(
            downExperts, x: expertHidden, into: expertOutput, ids: idsBuffer, idsOffset: routeOffset, used: used,
            itemStride: used * width, slotStride: width, slabBytes: try slabBytes(downExperts, rowsPerExpert: embeddingWidth),
            rowsPerExpert: embeddingWidth, batch: n)
        encoder.moeCombineBatch(
            expertOutputs: expertOutput, weights: weightsBuffer, weightsOffset: routeOffset, usedCount: used,
            count: embeddingWidth, batch: n, into: b.projected)
    }
}
