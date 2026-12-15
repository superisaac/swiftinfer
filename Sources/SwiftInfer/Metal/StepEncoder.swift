// StepEncoder: the Swift side of every kernel launch, and the command buffer they go into (course P004, P010, P015, P023,
// P041; plan sections 6.2, 7.8 and decision D4).
//
// A decode step is encoded as one sequence of dispatches into one command buffer and one compute encoder, with no CPU round
// trip in between. The encoder is serial, so each dispatch sees the results of the one before it. `MetalModel` and the kernel
// tests call the same methods, so what the parity tests check is what the model runs.
//
// Capture mode (course P042, plan 7.8) is the slow diagnostic path: after every `checkpoint` the work so far is committed and
// waited for, the named buffer is copied out, and a fresh command buffer is started. That costs a command buffer per
// checkpoint, which is why it is a mode and not the default. Without a capture closure `checkpoint` does nothing.

import Foundation
import Metal

/// The formats a kernel can read. Q4_0 and the K-quants arrive with M9 (plan section 2).
extension GGMLType {
    public var hasGPUKernel: Bool {
        switch self {
        case .f32, .f16, .bf16, .q8_0, .q4_0, .q6_K: return true
        default: return false
        }
    }

    /// The ending of the kernel names for this format (`gemv_q8_0`), or nil when there is no kernel.
    var kernelSuffix: String? {
        switch self {
        case .f32: return "f32"
        case .f16: return "f16"
        case .bf16: return "bf16"
        case .q8_0: return "q8_0"
        case .q4_0: return "q4_0"
        case .q6_K: return "q6_K"
        default: return nil
        }
    }

    /// Formats with an embedding-row kernel.
    var hasEmbedKernel: Bool {
        switch self {
        case .f32, .f16, .bf16, .q8_0, .q4_0: return true
        default: return false
        }
    }

    /// Formats with an expert (indirect) GEMV kernel.
    var hasExpertKernel: Bool {
        switch self {
        case .f32, .f16, .bf16, .q8_0, .q4_0: return true
        default: return false
        }
    }
}

/// Every compute pipeline of the decoder, built once.
/// A batched GEMV pipeline is found by weight format and tile.
private struct GemvBatchKey: Hashable {
    let type: GGMLType
    let tile: Int
}

struct KernelSet {
    private let embedPipelines: [GGMLType: MTLComputePipelineState]
    private let gemvPipelines: [GGMLType: MTLComputePipelineState]
    private let gemvExperts: [GGMLType: MTLComputePipelineState]
    private let embedBatchPipelines: [GGMLType: MTLComputePipelineState]
    /// `gemv_*_batch` of every format at every tile (`StepEncoder.gemvTiles`). The tile is a function constant (GEMV_TILE in
    /// Common.metal), so each tile of each format is a pipeline of its own.
    private let gemvBatchPipelines: [GemvBatchKey: MTLComputePipelineState]
    private let gemvExpertsBatchPipelines: [GGMLType: MTLComputePipelineState]
    let rmsNorm, ropeNorm, ropeNeox, kvAppend, attention, swiglu, addResidual, moeRouter, moeCombine: MTLComputePipelineState
    /// The batch versions of the kernels above that have a row index (M13; Batch.metal). `swiglu` and `addResidual` need none.
    let rmsNormBatch, ropeNormBatch, ropeNeoxBatch, kvAppendBatch, attentionBatch, gatherRows, moeRouterBatch, moeCombineBatch:
        MTLComputePipelineState

    init(context: MetalContext) throws {
        var embed: [GGMLType: MTLComputePipelineState] = [:]
        var gemv: [GGMLType: MTLComputePipelineState] = [:]
        var experts: [GGMLType: MTLComputePipelineState] = [:]
        var embedBatch: [GGMLType: MTLComputePipelineState] = [:]
        var gemvBatch: [GemvBatchKey: MTLComputePipelineState] = [:]
        var expertsBatch: [GGMLType: MTLComputePipelineState] = [:]
        for type in GGMLType.allCases {
            guard let suffix = type.kernelSuffix else { continue }
            if type.hasEmbedKernel {
                embed[type] = try context.pipeline("embed_row_" + suffix)
                embedBatch[type] = try context.pipeline("embed_row_" + suffix + "_batch")
            }
            gemv[type] = try context.pipeline("gemv_" + suffix)
            for tile in StepEncoder.gemvTiles {
                gemvBatch[GemvBatchKey(type: type, tile: tile)] = try context.pipeline("gemv_" + suffix + "_batch", constant: UInt32(tile))
            }
            if type.hasExpertKernel {
                experts[type] = try context.pipeline("gemv_" + suffix + "_experts")
                expertsBatch[type] = try context.pipeline("gemv_" + suffix + "_experts_batch")
            }
        }
        embedPipelines = embed
        gemvPipelines = gemv
        gemvExperts = experts
        embedBatchPipelines = embedBatch
        gemvBatchPipelines = gemvBatch
        gemvExpertsBatchPipelines = expertsBatch
        rmsNorm = try context.pipeline("rmsnorm")
        ropeNorm = try context.pipeline("rope_norm")
        ropeNeox = try context.pipeline("rope_neox")
        kvAppend = try context.pipeline("kv_append")
        attention = try context.pipeline("attention_decode")
        swiglu = try context.pipeline("swiglu")
        addResidual = try context.pipeline("add_residual")
        moeRouter = try context.pipeline("moe_router_topk")
        moeCombine = try context.pipeline("moe_combine")
        rmsNormBatch = try context.pipeline("rmsnorm_batch")
        ropeNormBatch = try context.pipeline("rope_norm_batch")
        ropeNeoxBatch = try context.pipeline("rope_neox_batch")
        kvAppendBatch = try context.pipeline("kv_append_batch")
        attentionBatch = try context.pipeline("attention_batch")
        gatherRows = try context.pipeline("gather_rows")
        moeRouterBatch = try context.pipeline("moe_router_topk_batch")
        moeCombineBatch = try context.pipeline("moe_combine_batch")
    }

    func embed(for type: GGMLType) throws -> MTLComputePipelineState {
        guard let pipeline = embedPipelines[type] else {
            throw MetalError.unsupported("\(type.name) has no embedding-row kernel; Q6_K is an output-head format here")
        }
        return pipeline
    }

    func gemv(for type: GGMLType) throws -> MTLComputePipelineState {
        guard let pipeline = gemvPipelines[type] else { throw MetalError.unsupported(Self.unsupportedMessage(type)) }
        return pipeline
    }

    func gemvExperts(for type: GGMLType) throws -> MTLComputePipelineState {
        guard let pipeline = gemvExperts[type] else { throw MetalError.unsupported(Self.unsupportedMessage(type)) }
        return pipeline
    }

    func embedBatch(for type: GGMLType) throws -> MTLComputePipelineState {
        guard let pipeline = embedBatchPipelines[type] else {
            throw MetalError.unsupported("\(type.name) has no embedding-row kernel; Q6_K is an output-head format here")
        }
        return pipeline
    }

    func gemvBatch(for type: GGMLType, tile: Int) throws -> MTLComputePipelineState {
        guard StepEncoder.gemvTiles.contains(tile) else {
            throw MetalError.invalidArgument("a batched GEMV takes a tile of \(StepEncoder.gemvTiles) vectors, not \(tile)")
        }
        guard let pipeline = gemvBatchPipelines[GemvBatchKey(type: type, tile: tile)] else {
            throw MetalError.unsupported(Self.unsupportedMessage(type))
        }
        return pipeline
    }

    func gemvExpertsBatch(for type: GGMLType) throws -> MTLComputePipelineState {
        guard let pipeline = gemvExpertsBatchPipelines[type] else { throw MetalError.unsupported(Self.unsupportedMessage(type)) }
        return pipeline
    }

    static func unsupportedMessage(_ type: GGMLType) -> String {
        "the Metal backend has no kernel for \(type.name) weights; it reads F32, F16, BF16, Q8_0, Q4_0 and Q6_K (Q4_K and Q5_K are the M9 stretch)"
    }
}

public final class StepEncoder {
    private let context: MetalContext
    let kernels: KernelSet
    private var commandBuffer: MTLCommandBuffer
    /// The compute encoder of the current command buffer. Internal: the batch kernels (StepEncoder+Batch.swift) encode through it.
    var encoder: MTLComputeCommandEncoder
    private let capture: CaptureHandler?
    private var finished = false
    /// How many kernels were dispatched, for the report and the tests.
    public internal(set) var dispatchCount = 0
    /// The GPU's own clock for the command buffers committed so far (more than one only in capture mode).
    public private(set) var gpuSeconds = 0.0

    /// Rows of the output that one threadgroup of a GEMV computes (`GEMV_ROWS_PER_GROUP` in Common.metal).
    static let gemvRowsPerGroup = 4
    /// Threads per threadgroup of the attention kernel; any multiple of 32 works.
    static let attentionThreads = 128
    /// The longest context `attention_decode` runs: its scores take four bytes per position of threadgroup memory, so this is 16 KiB
    /// of the 32 KiB (plan 7.8). By arithmetic the kernel's memory would hold 8,160 positions (32 KiB less the 128 bytes of reduction
    /// scratch), but nothing has run beyond this limit; a longer context is the online softmax of P019.
    public static let maximumContext = 4096

    init(context: MetalContext, kernels: KernelSet, capture: CaptureHandler? = nil) throws {
        self.context = context
        self.kernels = kernels
        self.capture = capture
        (commandBuffer, encoder) = try Self.begin(context)
    }

    public convenience init(context: MetalContext, capture: CaptureHandler? = nil) throws {
        try self.init(context: context, kernels: try KernelSet(context: context), capture: capture)
    }

    deinit {
        // An encoder that is released before `endEncoding` is a Metal assertion; an abandoned step must not trip it.
        if !finished { encoder.endEncoding() }
    }

    private static func begin(_ context: MetalContext) throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
        guard let commandBuffer = context.queue.makeCommandBuffer(), let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandFailed("could not create a command buffer")
        }
        return (commandBuffer, encoder)
    }

    // MARK: Committing

    /// Ends the step: commits the command buffer, waits for it, and throws if the GPU reported a failure.
    public func finish() throws {
        guard !finished else { return }
        try commitAndWait()
        finished = true
    }

    /// In capture mode: runs everything so far, copies out `count` floats of `buffer` under `name`, and goes on in a new command
    /// buffer. Without a capture closure: nothing.
    public func checkpoint(_ name: String, _ buffer: MTLBuffer, count: Int) throws {
        try checkpoint(name, buffer, byteOffset: 0, count: count)
    }

    /// A capture of `count` floats starting `byteOffset` bytes into the buffer (a layer's slot of a shared MoE buffer).
    public func checkpoint(_ name: String, _ buffer: MTLBuffer, byteOffset: Int, count: Int) throws {
        guard let capture else { return }
        try commitAndWait()
        capture(name, buffer.read(Float.self, count: count, byteOffset: byteOffset))
        (commandBuffer, encoder) = try Self.begin(context)
    }

    private func commitAndWait() throws {
        encoder.endEncoding()
        commandBuffer.commit()
        context.commandBuffersCommitted += 1
        commandBuffer.waitUntilCompleted()
        guard commandBuffer.status == .completed else {
            finished = true
            throw MetalError.commandFailed(commandBuffer.error.map { "\($0)" } ?? "status \(commandBuffer.status.rawValue)")
        }
        gpuSeconds += commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
    }

    // MARK: Argument helpers

    func setCount(_ value: Int, _ index: Int) {
        precondition(value >= 0 && value <= Int(UInt32.max), "a kernel argument must fit in 32 bits (byte offsets are not passed this way)")
        var argument = UInt32(value)
        encoder.setBytes(&argument, length: MemoryLayout<UInt32>.size, index: index)
    }

    func setFloat(_ value: Float, _ index: Int) {
        var argument = value
        encoder.setBytes(&argument, length: MemoryLayout<Float>.size, index: index)
    }

    func bind(_ buffer: MTLBuffer, _ index: Int) { encoder.setBuffer(buffer, offset: 0, index: index) }
    func bind(_ buffer: MTLBuffer, offset: Int, _ index: Int) { encoder.setBuffer(buffer, offset: offset, index: index) }
    func bind(_ weight: WeightBinding, _ index: Int) { encoder.setBuffer(weight.buffer, offset: weight.offset, index: index) }

    func require(_ buffer: MTLBuffer, floats: Int, _ what: String) {
        precondition(buffer.length >= floats * MemoryLayout<Float>.stride, "the \(what) buffer holds fewer than \(floats) floats")
    }

    /// One thread per element.
    func dispatch(_ pipeline: MTLComputePipelineState, elements: Int) {
        dispatchCount += 1
        let width = max(1, min(256, pipeline.maxTotalThreadsPerThreadgroup, elements))
        encoder.dispatchThreads(
            MTLSize(width: max(elements, 1), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    // MARK: Kernels

    /// `out = row token of table`, decoded to Float32 (course P013).
    public func embedRow(_ table: WeightBinding, token: Int, into out: MTLBuffer) throws {
        let pipeline = try kernels.embed(for: table.type)
        precondition(token >= 0 && token < table.rows, "token \(token) is not a row of the embedding table")
        require(out, floats: table.columns, "embedding output")
        encoder.setComputePipelineState(pipeline)
        bind(table, 0)
        bind(out, 1)
        setCount(token, 2)
        setCount(table.columns, 3)
        dispatch(pipeline, elements: table.columns)
    }

    /// `out = x / sqrt(mean(x^2) + epsilon) * weight` (course P010, plan C12). `weight` is an F32 vector; `out` is not `x`.
    public func rmsNorm(_ x: MTLBuffer, weight: WeightBinding, into out: MTLBuffer, epsilon: Float) {
        let count = weight.columns
        precondition(weight.type == .f32, "an RMSNorm weight is an F32 vector")
        require(x, floats: count, "RMSNorm input")
        require(out, floats: count, "RMSNorm output")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.rmsNorm)
        bind(x, 0)
        bind(weight, 1)
        bind(out, 2)
        setCount(count, 3)
        setFloat(epsilon, 4)
        let threads = min(256, kernels.rmsNorm.maxTotalThreadsPerThreadgroup) / 32 * 32
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// `y = weight · x` for a matrix in any format with a kernel (course P004, plan C1): `rows` outputs of `columns` inputs.
    public func gemv(_ weight: WeightBinding, x: MTLBuffer, into y: MTLBuffer) throws {
        let pipeline = try kernels.gemv(for: weight.type)
        guard let rowBytes = weight.type.rowByteCount(columns: weight.columns) else {
            throw MetalError.invalidArgument("\(weight.columns) columns is not a whole number of \(weight.type.name) blocks")
        }
        precondition(weight.offset + weight.rows * rowBytes <= weight.buffer.length, "the matrix extends past its buffer")
        require(x, floats: weight.columns, "matrix input")
        require(y, floats: weight.rows, "matrix output")
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(weight, 0)
        bind(x, 1)
        bind(y, 2)
        setCount(weight.rows, 3)
        setCount(weight.columns, 4)
        let groups = (weight.rows + Self.gemvRowsPerGroup - 1) / Self.gemvRowsPerGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.gemvRowsPerGroup, height: 1, depth: 1))
    }

    /// Rotates the first `2 * pairs` features of each of `headCount` heads of `x`, in place (course P015, plan C6).
    /// `cosines` and `sines` hold the angles of one position, `pairs` each.
    public func rope(
        _ x: MTLBuffer, cosines: MTLBuffer, sines: MTLBuffer, headCount: Int, headDimension: Int, pairs: Int, style: RopeStyle
    ) {
        precondition(pairs > 0 && 2 * pairs <= headDimension, "the rotated features must fit in a head")
        require(x, floats: headCount * headDimension, "RoPE vector")
        require(cosines, floats: pairs, "RoPE cosines")
        require(sines, floats: pairs, "RoPE sines")
        let pipeline = style == .norm ? kernels.ropeNorm : kernels.ropeNeox
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(x, 0)
        bind(cosines, 1)
        bind(sines, 2)
        setCount(headDimension, 3)
        setCount(pairs, 4)
        encoder.dispatchThreads(
            MTLSize(width: pairs, height: headCount, depth: 1), threadsPerThreadgroup: MTLSize(width: min(pairs, 32), height: 1, depth: 1))
    }

    /// Stores the key and value of `position` in `layer` of the cache (course P022).
    public func kvAppend(key: MTLBuffer, value: MTLBuffer, cache: MetalKVCache, layer: Int, position: Int) {
        let layout = cache.layout
        let width = layout.headCount * layout.headDimension
        precondition(layer >= 0 && layer < layout.layerCount && position >= 0 && position < layout.capacity, "the slot is outside the cache")
        require(key, floats: width, "key")
        require(value, floats: width, "value")
        encoder.setComputePipelineState(kernels.kvAppend)
        bind(key, 0)
        bind(value, 1)
        bind(cache.keys, 2)
        bind(cache.values, 3)
        setCount(layout.headCount, 4)
        setCount(layout.headDimension, 5)
        setCount(layout.capacity, 6)
        setCount(layer, 7)
        setCount(position, 8)
        setCount(layout.headStride, 9)
        setCount(layout.positionStride, 10)
        dispatch(kernels.kvAppend, elements: width)
    }

    /// Attention of one query vector over the first `visible` cached positions of `layer` (course P023, plan C13).
    public func attention(query: MTLBuffer, cache: MetalKVCache, layer: Int, visible: Int, queryHeadCount: Int, into out: MTLBuffer) {
        let layout = cache.layout
        precondition(visible >= 1 && visible <= layout.capacity && visible <= Self.maximumContext, "the attention kernel runs at most \(Self.maximumContext) positions")
        precondition(layer >= 0 && layer < layout.layerCount && queryHeadCount % layout.headCount == 0, "bad attention shape")
        require(query, floats: queryHeadCount * layout.headDimension, "attention query")
        require(out, floats: queryHeadCount * layout.headDimension, "attention output")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.attention)
        bind(query, 0)
        bind(cache.keys, 1)
        bind(cache.values, 2)
        bind(out, 3)
        setCount(layout.headDimension, 4)
        setCount(layout.headCount, 5)
        setCount(queryHeadCount / layout.headCount, 6)
        setCount(layout.capacity, 7)
        setCount(layer, 8)
        setCount(visible, 9)
        setFloat(Float(1 / Double(layout.headDimension).squareRoot()), 10)         // the scale is worked out in Double, as on the CPU
        setCount(layout.headStride, 11)
        setCount(layout.positionStride, 12)
        encoder.setThreadgroupMemoryLength(Self.attentionScoreBytes(visible: visible), index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: queryHeadCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.attentionThreads, height: 1, depth: 1))
    }

    /// The threadgroup memory that holds the scores of `visible` positions: four bytes each, in a multiple of 16 as Metal requires.
    static func attentionScoreBytes(visible: Int) -> Int {
        (visible * MemoryLayout<Float>.stride + 15) / 16 * 16
    }

    /// Routes one token: softmax over `expertCount`, then `usedCount` rounds of arg-max, ties to the lower id (plan 4.4).
    /// `ids` and `weights` are bound at the layer's slot, so every layer's decision stays in the same buffers.
    public func moeRouterTopK(
        logits: MTLBuffer, ids: MTLBuffer, idsOffset: Int, weights: MTLBuffer, weightsOffset: Int,
        expertCount: Int, usedCount: Int, renormalize: Bool, scale: Float
    ) {
        precondition(expertCount >= 1 && usedCount >= 1 && usedCount <= expertCount, "bad top-k shape")
        require(logits, floats: expertCount, "router logits")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.moeRouter)
        bind(logits, 0)
        bind(ids, offset: idsOffset, 1)
        bind(weights, offset: weightsOffset, 2)
        setCount(expertCount, 3)
        setCount(usedCount, 4)
        setCount(renormalize ? 1 : 0, 5)
        setFloat(scale, 6)
        encoder.setThreadgroupMemoryLength((expertCount * MemoryLayout<Float>.stride + 15) / 16 * 16, index: 0)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }

    /// One expert's GEMV: the same kernel as `gemv`, with the expert id read on the GPU and `slabBytes` between experts.
    public func gemvExperts(
        _ weight: WeightBinding, x: MTLBuffer, xOffset: Int, into y: MTLBuffer, yOffset: Int, ids: MTLBuffer, idsOffset: Int,
        slot: Int, slabBytes: Int, rowsPerExpert: Int
    ) throws {
        let pipeline = try kernels.gemvExperts(for: weight.type)
        precondition(slot >= 0 && slot <= Int(UInt32.max) && slabBytes > 0 && rowsPerExpert > 0, "bad expert arguments")
        require(x, floats: weight.columns, "expert input")
        dispatchCount += 1
        encoder.setComputePipelineState(pipeline)
        bind(weight, 0)
        bind(x, offset: xOffset, 1)
        bind(y, offset: yOffset, 2)
        setCount(rowsPerExpert, 3)
        setCount(weight.columns, 4)
        bind(ids, offset: idsOffset, 5)
        setCount(slot, 6)
        var slab = UInt64(slabBytes)
        encoder.setBytes(&slab, length: MemoryLayout<UInt64>.size, index: 7)
        let groups = (rowsPerExpert + Self.gemvRowsPerGroup - 1) / Self.gemvRowsPerGroup
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32 * Self.gemvRowsPerGroup, height: 1, depth: 1))
    }

    /// `out = Σ weights[k] · expertOutputs[k]`, the MoE branch before the residual add.
    public func moeCombine(
        expertOutputs: MTLBuffer, weights: MTLBuffer, weightsOffset: Int, usedCount: Int, count: Int, into out: MTLBuffer
    ) {
        require(expertOutputs, floats: usedCount * count, "expert outputs")
        require(out, floats: count, "MoE output")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.moeCombine)
        bind(expertOutputs, 0)
        bind(weights, offset: weightsOffset, 1)
        bind(out, 2)
        setCount(count, 3)
        setCount(usedCount, 4)
        dispatch(kernels.moeCombine, elements: count)
    }

    /// A capture of the router's ids, which are UInt32 in the buffer and Float in the capture list.
    public func checkpointIDs(_ name: String, _ buffer: MTLBuffer, offset: Int, count: Int) throws {
        guard let capture else { return }
        try commitAndWait()
        let ids = buffer.read(UInt32.self, count: count, byteOffset: offset)
        capture(name, ids.map { Float($0) })
        (commandBuffer, encoder) = try Self.begin(context)
    }

    /// `out = silu(gate) * up` (course P008).
    public func swiglu(gate: MTLBuffer, up: MTLBuffer, into out: MTLBuffer, count: Int) {
        require(gate, floats: count, "gate")
        require(up, floats: count, "up")
        require(out, floats: count, "SwiGLU output")
        encoder.setComputePipelineState(kernels.swiglu)
        bind(gate, 0)
        bind(up, 1)
        bind(out, 2)
        setCount(count, 3)
        dispatch(kernels.swiglu, elements: count)
    }

    /// `out[outOffset...] = silu(gate) * up`, for one expert's slot of a shared buffer.
    public func swiglu(gate: MTLBuffer, up: MTLBuffer, into out: MTLBuffer, outOffset: Int, count: Int) {
        require(gate, floats: count, "gate")
        require(up, floats: count, "up")
        dispatchCount += 1
        encoder.setComputePipelineState(kernels.swiglu)
        bind(gate, 0)
        bind(up, 1)
        bind(out, offset: outOffset, 2)
        setCount(count, 3)
        dispatch(kernels.swiglu, elements: count)
    }

    /// `x += y`, the residual connection, in place.
    public func addResidual(_ x: MTLBuffer, _ y: MTLBuffer, count: Int) {
        require(x, floats: count, "residual stream")
        require(y, floats: count, "residual addend")
        encoder.setComputePipelineState(kernels.addResidual)
        bind(x, 0)
        bind(y, 1)
        setCount(count, 2)
        dispatch(kernels.addResidual, elements: count)
    }
}
