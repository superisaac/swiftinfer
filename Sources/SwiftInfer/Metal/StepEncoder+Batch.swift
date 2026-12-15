// The batch kernels of M13 as StepEncoder methods (Batch.metal and BatchGemv.metal; plan 7.12, decision D18; course P045).
//
// One method per kernel, named after the single-token method it extends with a row dimension. Every activation of a batched step is
// a matrix of one row per item (`x[item][feature]`), and a method dispatches ONE kernel for the whole batch, so the dispatch count of
// a step does not depend on the batch size. The buffer indices and the grid of each method are the shader's: the argument lists in
// Batch.metal are the reference, and the tests run every method against its single-token kernel.
//
// The element-wise kernels (`swiglu`, `addResidual`) have no batch version: the model calls them with `batch * width` elements.

import Foundation
import Metal

/// One token of a batch as the kernels read it: `BatchItem` in Common.metal, four 32-bit words (16 bytes).
struct BatchItemRecord: Equatable {
    var token: UInt32
    var slot: UInt32
    var position: UInt32
    var reserved: UInt32 = 0
}

extension StepEncoder {
    /// The most vectors that one tile of `gemv_*_batch` multiplies per weight load (`GEMV_BATCH_MAX` in Common.metal; a test compares
    /// the two). A batch of more vectors is covered by more threadgroups in the grid's y dimension, and re-reads the weights once per tile.
    static let gemvBatchMax = 8

    /// The tiles that a batched GEMV is built for: the powers of two up to `gemvBatchMax`. The tile is a function constant of the
    /// kernel (GEMV_TILE), so each is a pipeline of its own (`KernelSet.gemvBatch(for:tile:)`).
    static let gemvTiles = [1, 2, 4, 8]

    /// The tile a batch of `batch` vectors runs with: the batch rounded up to a power of two, at most `gemvBatchMax`. A batch of one
    /// takes the tile of one, which is the single-token kernel's cost; a batch of three takes four, whose fourth vector repeats the
    /// third and is not stored. A batch of more than `gemvBatchMax` takes whole tiles, and a last one that may be ragged.
    static func gemvTile(batch: Int) -> Int {
        precondition(batch >= 1, "a batch has at least one row")
        return gemvTiles.first { $0 >= batch } ?? gemvBatchMax
    }

    // MARK: Helpers

    /// A 64-bit kernel argument: the strides of a cache of several slots can pass 4 Gi elements.
    private func setWide(_ value: Int, _ index: Int) {
        precondition(value >= 0, "a stride cannot be negative")
        var argument = UInt64(value)
        encoder.setBytes(&argument, length: MemoryLayout<UInt64>.size, index: index)
    }

    private func requireItems(_ items: MTLBuffer, batch: Int) {
        precondition(batch >= 1, "a batch has at least one row")
        precondition(items.length >= batch * MemoryLayout<BatchItemRecord>.stride, "the item buffer holds fewer than \(batch) items")
    }

    /// One thread per element of a `width` by `height` grid. The rows of a batch are independent of each other and of the shape of
    /// the threadgroups, so the shape only matters for speed.
    private func dispatchGrid(_ pipeline: MTLComputePipelineState, width: Int, height: Int) {
        dispatchCount += 1
        let across = max(1, min(256, pipeline.maxTotalThreadsPerThreadgroup, width))
        encoder.dispatchThreads(
            MTLSize(width: max(width, 1), height: max(height, 1), depth: 1), threadsPerThreadgroup: MTLSize(width: across, height: 1, depth: 1))
    }

    // MARK: Kernels

    /// Row `i` of `out` is row `items[i].token` of `table`, decoded to Float32, for `batch` items.
    func embedRows(_ table: WeightBinding, items: MTLBuffer, batch: Int, into out: MTLBuffer) throws {
        let pipeline = try kernels.embedBatch(for: table.type)
        requireItems(items, batch: batch)
        require(out, floats: batch * table.columns, "embedding output")
        encoder.setComputePipelineState(pipeline)
        bind(table, 0)
        bind(out, 1)
        bind(items, 2)
        setCount(table.columns, 3)
        dispatchGrid(pipeline, width: table.columns, height: batch)
    }

    /// `rmsNorm` of each of `rows` rows. `out` is not `x`.
    func rmsNormRows(_ x: MTLBuffer, weight: WeightBinding, into out: MTLBuffer, rows: Int, epsilon: Float) {
        let count = weight.columns
        precondition(weight.type == .f32, "an RMSNorm weight is an F32 vector")
        precondition(rows >= 1, "a batch has at least one row")
        require(x, floats: rows * count, "RMSNorm input")
        require(out, floats: rows * count, "RMSNorm output")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.rmsNormBatch)
        bind(x, 0)
        bind(weight, 1)
        bind(out, 2)
        setCount(count, 3)
        setFloat(epsilon, 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: Self.rmsNormBatchThreads(kernels), height: 1, depth: 1))
    }

    /// Threads per threadgroup of `rmsnorm_batch`. Equal to the single-token kernel's by construction (and a test checks it): the
    /// number of threads decides how a row's sum of squares is grouped, which decides its last bit.
    static func rmsNormBatchThreads(_ kernels: KernelSet) -> Int {
        min(256, kernels.rmsNormBatch.maxTotalThreadsPerThreadgroup) / 32 * 32
    }

    /// `y = weight · x` for each of `batch` vectors: `x` is `batch` rows of `columns` inputs, `y` receives `batch` rows of `rows`
    /// outputs. The weights are read once per tile of `gemvTile(batch:)` vectors, not once per vector.
    func gemvBatch(_ weight: WeightBinding, x: MTLBuffer, into y: MTLBuffer, batch: Int) throws {
        let tile = Self.gemvTile(batch: batch)
        let pipeline = try kernels.gemvBatch(for: weight.type, tile: tile)
        guard let rowBytes = weight.type.rowByteCount(columns: weight.columns) else {
            throw MetalError.invalidArgument("\(weight.columns) columns is not a whole number of \(weight.type.name) blocks")
        }
        precondition(batch >= 1, "a batch has at least one row")
        precondition(weight.offset + weight.rows * rowBytes <= weight.buffer.length, "the matrix extends past its buffer")
        require(x, floats: batch * weight.columns, "matrix input")
        require(y, floats: batch * weight.rows, "matrix output")
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(weight, 0)
        bind(x, 1)
        bind(y, 2)
        setCount(weight.rows, 3)
        setCount(weight.columns, 4)
        setCount(batch, 5)
        let groups = (weight.rows + Self.gemvRowsPerGroup - 1) / Self.gemvRowsPerGroup
        let tiles = (batch + tile - 1) / tile
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: tiles, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.gemvRowsPerGroup, height: 1, depth: 1))
    }

    /// Rotates the first `2 * pairs` features of each head of each of `batch` rows of `x`, in place. Row `i` has its own angles:
    /// `cosines` and `sines` hold `batch` rows of `pairs` values.
    func ropeBatch(
        _ x: MTLBuffer, cosines: MTLBuffer, sines: MTLBuffer, headCount: Int, headDimension: Int, pairs: Int, style: RopeStyle, batch: Int
    ) {
        precondition(pairs > 0 && 2 * pairs <= headDimension, "the rotated features must fit in a head")
        precondition(batch >= 1, "a batch has at least one row")
        require(x, floats: batch * headCount * headDimension, "RoPE vector")
        require(cosines, floats: batch * pairs, "RoPE cosines")
        require(sines, floats: batch * pairs, "RoPE sines")
        let pipeline = style == .norm ? kernels.ropeNormBatch : kernels.ropeNeoxBatch
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(x, 0)
        bind(cosines, 1)
        bind(sines, 2)
        setCount(headDimension, 3)
        setCount(pairs, 4)
        setCount(headCount, 5)
        encoder.dispatchThreads(
            MTLSize(width: pairs, height: headCount, depth: batch), threadsPerThreadgroup: MTLSize(width: min(pairs, 32), height: 1, depth: 1))
    }

    /// Stores row `i` of `key` and `value` at `items[i]`'s slot and position of `layer`: the whole batch in one dispatch, before the
    /// attention that follows reads it.
    func kvAppendBatch(key: MTLBuffer, value: MTLBuffer, items: MTLBuffer, cache: MetalKVCache, layer: Int, batch: Int) {
        let layout = cache.layout
        let width = layout.headCount * layout.headDimension
        precondition(layer >= 0 && layer < layout.layerCount, "the layer is outside the cache")
        requireItems(items, batch: batch)
        require(key, floats: batch * width, "key")
        require(value, floats: batch * width, "value")
        encoder.setComputePipelineState(kernels.kvAppendBatch)
        bind(key, 0)
        bind(value, 1)
        bind(cache.keys, 2)
        bind(cache.values, 3)
        bind(items, 4)
        setCount(layout.headCount, 5)
        setCount(layout.headDimension, 6)
        setCount(layer, 7)
        setWide(layout.slotStride, 8)
        setWide(layout.layerStride, 9)
        setCount(layout.headStride, 10)
        setCount(layout.positionStride, 11)
        dispatchGrid(kernels.kvAppendBatch, width: width, height: batch)
    }

    /// Attention of each of `batch` query rows over its own slot's first `position + 1` cached positions of `layer`. `maxVisible` is
    /// the largest `position + 1` of the batch: it sizes the threadgroup memory of the scores, and every item's `position + 1` must fit.
    func attentionBatch(
        query: MTLBuffer, cache: MetalKVCache, items: MTLBuffer, layer: Int, maxVisible: Int, queryHeadCount: Int, batch: Int,
        into out: MTLBuffer
    ) {
        let layout = cache.layout
        precondition(maxVisible >= 1 && maxVisible <= layout.capacity && maxVisible <= Self.maximumContext,
                     "the attention kernel runs at most \(Self.maximumContext) positions")
        precondition(layer >= 0 && layer < layout.layerCount && queryHeadCount % layout.headCount == 0, "bad attention shape")
        requireItems(items, batch: batch)
        require(query, floats: batch * queryHeadCount * layout.headDimension, "attention query")
        require(out, floats: batch * queryHeadCount * layout.headDimension, "attention output")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.attentionBatch)
        bind(query, 0)
        bind(cache.keys, 1)
        bind(cache.values, 2)
        bind(out, 3)
        bind(items, 4)
        setCount(layout.headDimension, 5)
        setCount(queryHeadCount, 6)
        setCount(queryHeadCount / layout.headCount, 7)
        setCount(layer, 8)
        setFloat(Float(1 / Double(layout.headDimension).squareRoot()), 9)         // the scale is worked out in Double, as on the CPU
        setWide(layout.slotStride, 10)
        setWide(layout.layerStride, 11)
        setCount(layout.headStride, 12)
        setCount(layout.positionStride, 13)
        encoder.setThreadgroupMemoryLength(Self.attentionScoreBytes(visible: maxVisible), index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: queryHeadCount, height: batch, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.attentionThreads, height: 1, depth: 1))
    }

    /// `out[r] = source[rows[r]]` for `count` rows of `width` floats: the rows of a batch that want logits, packed together.
    func gatherRows(_ source: MTLBuffer, sourceRows: Int, rows: MTLBuffer, count: Int, width: Int, into out: MTLBuffer) {
        precondition(count >= 1, "there is nothing to gather")
        precondition(rows.length >= count * MemoryLayout<UInt32>.stride, "the row-index buffer holds fewer than \(count) entries")
        require(source, floats: sourceRows * width, "gather source")
        require(out, floats: count * width, "gather output")
        encoder.setComputePipelineState(kernels.gatherRows)
        bind(source, 0)
        bind(out, 1)
        bind(rows, 2)
        setCount(width, 3)
        dispatchGrid(kernels.gatherRows, width: width, height: count)
    }

    /// The router of each of `batch` items: the softmax over `expertCount` and `usedCount` rounds of arg-max. `ids` and `weights` are
    /// bound at the layer's block (`idsOffset` and `weightsOffset` in bytes) and receive `usedCount` entries per item.
    func moeRouterTopKBatch(
        logits: MTLBuffer, ids: MTLBuffer, idsOffset: Int, weights: MTLBuffer, weightsOffset: Int,
        expertCount: Int, usedCount: Int, renormalize: Bool, scale: Float, batch: Int
    ) {
        precondition(expertCount >= 1 && usedCount >= 1 && usedCount <= expertCount, "bad top-k shape")
        precondition(batch >= 1, "a batch has at least one row")
        require(logits, floats: batch * expertCount, "router logits")
        precondition(ids.length >= idsOffset + batch * usedCount * MemoryLayout<UInt32>.stride, "the expert-id buffer is too small")
        precondition(weights.length >= weightsOffset + batch * usedCount * MemoryLayout<Float>.stride, "the expert-weight buffer is too small")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.moeRouterBatch)
        bind(logits, 0)
        bind(ids, offset: idsOffset, 1)
        bind(weights, offset: weightsOffset, 2)
        setCount(expertCount, 3)
        setCount(usedCount, 4)
        setCount(renormalize ? 1 : 0, 5)
        setFloat(scale, 6)
        encoder.setThreadgroupMemoryLength((expertCount * MemoryLayout<Float>.stride + 15) / 16 * 16, index: 0)
        encoder.dispatchThreadgroups(MTLSize(width: batch, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }

    /// The expert GEMV of every (item, selected expert) pair of the batch in one dispatch. Pair `p = item * used + slot` multiplies
    /// expert `ids[p]` by the vector at `x + item * itemStride + slot * slotStride` (both in floats) and writes row `p` of `y`.
    /// The gate and up projections read one vector per item (`itemStride` = the width, `slotStride` = 0); the down projection reads
    /// one hidden vector per pair (`itemStride` = `used` hidden widths, `slotStride` = one).
    func gemvExpertsBatch(
        _ weight: WeightBinding, x: MTLBuffer, into y: MTLBuffer, ids: MTLBuffer, idsOffset: Int, used: Int,
        itemStride: Int, slotStride: Int, slabBytes: Int, rowsPerExpert: Int, batch: Int
    ) throws {
        let pipeline = try kernels.gemvExpertsBatch(for: weight.type)
        precondition(used >= 1 && batch >= 1 && slabBytes > 0 && rowsPerExpert > 0, "bad expert arguments")
        precondition((batch * used - 1) <= Int(UInt32.max) && itemStride >= 0 && slotStride >= 0, "bad expert strides")
        require(x, floats: (batch - 1) * itemStride + (used - 1) * slotStride + weight.columns, "expert input")
        require(y, floats: batch * used * rowsPerExpert, "expert output")
        precondition(ids.length >= idsOffset + batch * used * MemoryLayout<UInt32>.stride, "the expert-id buffer is too small")
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(weight, 0)
        bind(x, 1)
        bind(y, 2)
        setCount(rowsPerExpert, 3)
        setCount(weight.columns, 4)
        bind(ids, offset: idsOffset, 5)
        setCount(used, 6)
        setWide(slabBytes, 7)
        setCount(itemStride, 8)
        setCount(slotStride, 9)
        let groups = (rowsPerExpert + Self.gemvRowsPerGroup - 1) / Self.gemvRowsPerGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: batch * used, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.gemvRowsPerGroup, height: 1, depth: 1))
    }

    /// `out[b] = Σ_k weights[b][k] · expertOutputs[b][k]` for each of `batch` items: the MoE branch before the residual add.
    func moeCombineBatch(
        expertOutputs: MTLBuffer, weights: MTLBuffer, weightsOffset: Int, usedCount: Int, count: Int, batch: Int, into out: MTLBuffer
    ) {
        precondition(usedCount >= 1 && batch >= 1, "bad combine shape")
        require(expertOutputs, floats: batch * usedCount * count, "expert outputs")
        require(out, floats: batch * count, "MoE output")
        precondition(weights.length >= weightsOffset + batch * usedCount * MemoryLayout<Float>.stride, "the expert-weight buffer is too small")
        encoder.setComputePipelineState(kernels.moeCombineBatch)
        bind(expertOutputs, 0)
        bind(weights, offset: weightsOffset, 1)
        bind(out, 2)
        setCount(count, 3)
        setCount(usedCount, 4)
        dispatchGrid(kernels.moeCombineBatch, width: count, height: batch)
    }
}
