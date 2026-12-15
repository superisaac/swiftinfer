// MetalModel: the dense decoder on the GPU (course P035, P040, P041; plan sections 6.2, 7.8 and decisions D2, D4, D6).
//
// It runs the same algorithm as `CPUModel`, one token at a time, and conforms to the same `DecoderBackend`, so the session, the
// sampler and the CLI do not know which one they drive. What differs is where the work happens:
//
//   - the weights stay in the mapped file, bound to the GPU as one buffer (`WeightStore`), and the kernels read the quantized
//     blocks in place;
//   - the activations and the KV cache live in GPU buffers allocated once (`ScratchPlan`, `MetalKVCache`);
//   - a whole step is encoded into ONE command buffer (D4): the CPU writes the RoPE angles, encodes 16 dispatches per layer
//     (the embedding, the final norm and the output matrix are three more), commits, waits, and reads the logits. Nothing
//     returns to the CPU in between.
//
// The CPU model is the oracle: the tests run both on the same weights and compare every named intermediate, in order
// (`Captures.swift`), so a disagreement is reported at the first kernel where it starts (course P042).
//
// M13 adds a second way in, `stepBatch` (MetalModel+Batch.swift): many tokens of many sequences in one forward pass, each sequence
// in its own KV cache slot. `step` is unchanged and works on slot 0; the batch path is checked against it, bit for bit.

import Foundation
import Metal

/// Where the time of one decode step went. Meaningless in capture mode, which commits many command buffers.
public struct StepTiming: Sendable {
    /// Writing the RoPE angles and encoding every dispatch.
    public var encodeSeconds: Double
    /// The GPU's own clock for the command buffer.
    public var gpuSeconds: Double
    /// From commit to completion as the CPU saw it: the GPU time plus the cost of getting the work started and noticing the end.
    public var waitSeconds: Double
}

public final class MetalModel: DecoderBackend {
    /// The bindings of one block's tensors.
    struct BoundLayer {
        let attentionNorm, query, key, value, output, feedForwardNorm: WeightBinding
        let queryNorm, keyNorm: WeightBinding?
        let dense: (gate: WeightBinding, up: WeightBinding, down: WeightBinding)?
        let router, gateExperts, upExperts, downExperts: WeightBinding?
    }

    public let weights: ModelWeights
    public let context: MetalContext
    public let store: WeightStore
    public let cache: MetalKVCache
    public let scratch: ScratchBuffers
    /// How long it took to build the compute pipelines of the decoder, and to wrap the file in a GPU buffer (plan risk R6).
    public let pipelineSeconds: Double
    public let weightBufferSeconds: Double
    /// The timing of the last completed step.
    public internal(set) var lastStepTiming: StepTiming?
    /// `--trace-moe`: called after the step's command buffer has completed, with each layer's route. nil: no readback.
    public var onMoE: ((MoERoute) -> Void)?
    /// How many kernels the last completed step dispatched: the embedding, 16 per layer and the final norm and output matrix, so
    /// 1 + 16 * 30 + 2 = 483 for SmolLM2 (the plan's section 10 guessed about 425).
    public internal(set) var lastDispatchCount = 0

    let kernels: KernelSet
    let layers: [BoundLayer]
    let embedding: WeightBinding
    let outputNorm: WeightBinding
    let head: WeightBinding
    /// The most tokens one `stepBatch` takes: the rows of the batch scratch buffers.
    public let maxBatch: Int
    /// Allocated by the first batch step, so a model that only ever runs one sequence pays nothing for the batch path.
    var batchScratch: BatchScratch?

    /// - Parameter capacity: how many positions the cache reserves. At most `StepEncoder.maximumContext`.
    /// - Parameter context: an existing GPU context to share. nil: a new one is made.
    /// - Parameter layoutStyle: head-major (the default) or token-major; M6's experiment measures both (plan P024).
    /// - Parameter slots: how many independent sequences the cache holds, `capacity` positions each (M13). `step` uses slot 0.
    /// - Parameter maxBatch: the most tokens one `stepBatch` takes.
    public init(
        weights: ModelWeights, capacity: Int, context: MetalContext? = nil, layoutStyle: KVLayoutStyle = .headMajor,
        slots: Int = 1, maxBatch: Int = 16
    ) throws {
        let config = weights.config
        guard maxBatch >= 1 else {
            throw MetalError.invalidArgument("the batch size is \(maxBatch), but it must be at least 1")
        }
        guard weights.tokenEmbedding.type.hasEmbedKernel else {
            throw MetalError.unsupported(
                "tensor token_embd.weight: the Metal backend has no embedding-row kernel for \(weights.tokenEmbedding.type.name)")
        }
        guard capacity <= StepEncoder.maximumContext else {
            throw MetalError.unsupported(
                "a context of \(capacity) positions is longer than the \(StepEncoder.maximumContext) that the attention kernel runs, with the scores of a head in threadgroup memory (the online softmax of P019 would lift the limit)")
        }
        let context = try context ?? MetalContext()
        let storeStart = DispatchTime.now().uptimeNanoseconds
        let store = try WeightStore(file: weights.file, context: context)
        let storeEnd = DispatchTime.now().uptimeNanoseconds

        // Every tensor must have a kernel, checked now and by name, not when the first token meets it.
        func bound(_ tensor: TensorInfo) throws -> WeightBinding {
            guard tensor.type.hasGPUKernel else {
                throw MetalError.unsupported("tensor \(tensor.name): " + KernelSet.unsupportedMessage(tensor.type))
            }
            return store.binding(tensor)
        }
        func norm(_ name: String) throws -> WeightBinding { try store.binding(named: name) }

        var boundLayers: [BoundLayer] = []
        for (index, layer) in weights.layers.enumerated() {
            let prefix = "blk.\(index)."
            let dense: (gate: WeightBinding, up: WeightBinding, down: WeightBinding)? = try layer.dense.map {
                (gate: try bound($0.gate), up: try bound($0.up), down: try bound($0.down))
            }
            let moe: (router: WeightBinding, gateExperts: WeightBinding, upExperts: WeightBinding, downExperts: WeightBinding)? =
                try layer.moe.map {
                    for tensor in [$0.gateExperts, $0.upExperts, $0.downExperts] where !tensor.type.hasExpertKernel {
                        throw MetalError.unsupported("the Metal backend has no expert kernel for \(tensor.type.name) weights")
                    }
                    return (router: try bound($0.router), gateExperts: try bound($0.gateExperts),
                            upExperts: try bound($0.upExperts), downExperts: try bound($0.downExperts))
                }
            boundLayers.append(BoundLayer(
                attentionNorm: try norm(prefix + "attn_norm.weight"), query: try bound(layer.query), key: try bound(layer.key),
                value: try bound(layer.value), output: try bound(layer.output), feedForwardNorm: try norm(prefix + "ffn_norm.weight"),
                queryNorm: try layer.queryNorm.map { _ in try norm(prefix + "attn_q_norm.weight") },
                keyNorm: try layer.keyNorm.map { _ in try norm(prefix + "attn_k_norm.weight") },
                dense: dense,
                router: moe?.router, gateExperts: moe?.gateExperts, upExperts: moe?.upExperts, downExperts: moe?.downExperts))
        }

        self.context = context
        self.weights = weights
        self.store = store
        let kernelStart = DispatchTime.now().uptimeNanoseconds
        self.kernels = try KernelSet(context: context)
        self.pipelineSeconds = Double(DispatchTime.now().uptimeNanoseconds - kernelStart) / 1e9
        self.weightBufferSeconds = Double(storeEnd - storeStart) / 1e9
        self.cache = try MetalKVCache(
            layout: try KVLayout(
                layerCount: config.blockCount, headCount: config.headCountKV, headDimension: config.headDimension,
                capacity: capacity, slotCount: slots, style: layoutStyle),
            context: context)
        self.maxBatch = maxBatch
        self.scratch = try ScratchBuffers(plan: ScratchPlan(config: config, vocabulary: weights.vocabularySize), context: context)
        self.embedding = try bound(weights.tokenEmbedding)
        self.outputNorm = try norm("output_norm.weight")
        self.head = try bound(weights.outputProjection)
        self.layers = boundLayers
    }

    // MARK: DecoderBackend

    public var vocabularySize: Int { weights.vocabularySize }
    public var capacity: Int { cache.layout.capacity }
    public var cachedLength: Int { cache.length }
    public var kvLayout: KVLayout { cache.layout }

    public func truncateCache(to length: Int) throws {
        try cache.truncate(to: length)
    }

    public func step(token: Int, position: Int) throws -> [Float] {
        try step(token: token, position: position, capture: nil)
    }

    /// Runs one token. With a `capture` closure the step runs in capture mode: slowly, one command buffer per checkpoint, and the
    /// closure sees every named intermediate in order. The logits are the same either way.
    public func step(token: Int, position: Int, capture: CaptureHandler?) throws -> [Float] {
        let config = weights.config
        // Everything that can be checked is checked before the GPU is touched, as on the CPU.
        guard (0..<vocabularySize).contains(token) else {
            throw ModelError.invalidToken(token, vocabularySize: vocabularySize)
        }
        guard position == cache.length else {
            throw KVCacheError.positionNotSequential(layer: 0, expected: cache.length, got: position)
        }
        guard position < cache.layout.capacity else {
            throw KVCacheError.capacityExceeded(position: position, capacity: cache.layout.capacity)
        }

        // The angles of this position, in Double on the CPU, rounded once to Float for every layer to share.
        let angles = RopeAngles(position: position, rotatedFeatures: config.ropeDimensionCount, base: config.ropeFrequencyBase)
        scratch.cosines.write(angles.cosines.map(Float.init))
        scratch.sines.write(angles.sines.map(Float.init))

        let start = DispatchTime.now().uptimeNanoseconds
        let encoder = try StepEncoder(context: context, kernels: kernels, capture: capture)
        try encode(into: encoder, token: token, position: position)
        let encoded = DispatchTime.now().uptimeNanoseconds
        try encoder.finish()
        let done = DispatchTime.now().uptimeNanoseconds
        cache.commitAppend()
        if let onMoE, config.isMoE, let idsBuffer = scratch.expertIDs, let weightsBuffer = scratch.expertWeights {
            let used = config.expertUsedCount
            for layer in 0..<layers.count {
                let offset = layer * used * MemoryLayout<UInt32>.stride
                let ids = idsBuffer.read(UInt32.self, count: used, byteOffset: offset).map(Int.init)
                let weights = weightsBuffer.read(Float.self, count: used, byteOffset: offset)
                onMoE(MoERoute(layer: layer, position: position, expertIDs: ids, weights: weights, probabilities: []))
            }
        }
        lastDispatchCount = encoder.dispatchCount
        lastStepTiming = StepTiming(
            encodeSeconds: Double(encoded - start) / 1e9, gpuSeconds: encoder.gpuSeconds, waitSeconds: Double(done - encoded) / 1e9)
        return scratch.logits.read(Float.self, count: vocabularySize)
    }

    // MARK: One step, as dispatches

    /// The whole forward pass of one token. Each `checkpoint` names an intermediate in llama.cpp's vocabulary where it has one.
    private func encode(into encoder: StepEncoder, token: Int, position: Int) throws {
        let config = weights.config
        let s = scratch
        let embeddingWidth = config.embeddingLength
        let epsilon = config.rmsEpsilon
        let pairs = config.ropeDimensionCount / 2

        try encoder.embedRow(embedding, token: token, into: s.x)
        try encoder.checkpoint(CaptureName.embedding, s.x, count: embeddingWidth)

        for (index, layer) in layers.enumerated() {
            // Attention
            encoder.rmsNorm(s.x, weight: layer.attentionNorm, into: s.xn, epsilon: epsilon)
            try encoder.checkpoint(CaptureName.attentionNorm(index), s.xn, count: embeddingWidth)
            try encoder.gemv(layer.query, x: s.xn, into: s.q)
            try encoder.gemv(layer.key, x: s.xn, into: s.k)
            try encoder.gemv(layer.value, x: s.xn, into: s.v)
            // Whole-vector QK-norm before RoPE (plan C7), as llama.cpp's olmoe graph does; the norm writes another buffer.
            var queryBuffer = s.q
            var keyBuffer = s.k
            if let queryNorm = layer.queryNorm, let keyNorm = layer.keyNorm {
                encoder.rmsNorm(s.q, weight: queryNorm, into: s.qn, epsilon: epsilon)
                encoder.rmsNorm(s.k, weight: keyNorm, into: s.kn, epsilon: epsilon)
                queryBuffer = s.qn
                keyBuffer = s.kn
            }
            encoder.rope(queryBuffer, cosines: s.cosines, sines: s.sines, headCount: config.headCount,
                         headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle)
            encoder.rope(keyBuffer, cosines: s.cosines, sines: s.sines, headCount: config.headCountKV,
                         headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle)
            try encoder.checkpoint(CaptureName.query(index), queryBuffer, count: config.queryWidth)
            try encoder.checkpoint(CaptureName.key(index), keyBuffer, count: config.keyValueWidth)
            try encoder.checkpoint(CaptureName.value(index), s.v, count: config.keyValueWidth)
            encoder.kvAppend(key: keyBuffer, value: s.v, cache: cache, layer: index, position: position)
            encoder.attention(query: queryBuffer, cache: cache, layer: index, visible: position + 1, queryHeadCount: config.headCount, into: s.attended)
            try encoder.checkpoint(CaptureName.attentionContext(index), s.attended, count: config.queryWidth)
            try encoder.gemv(layer.output, x: s.attended, into: s.projected)
            encoder.addResidual(s.x, s.projected, count: embeddingWidth)
            try encoder.checkpoint(CaptureName.attentionResidual(index), s.x, count: embeddingWidth)

            // Feed-forward
            encoder.rmsNorm(s.x, weight: layer.feedForwardNorm, into: s.xn, epsilon: epsilon)
            try encoder.checkpoint(CaptureName.feedForwardNorm(index), s.xn, count: embeddingWidth)
            if let dense = layer.dense {
                try encoder.gemv(dense.gate, x: s.xn, into: s.gate)
                try encoder.gemv(dense.up, x: s.xn, into: s.up)
                encoder.swiglu(gate: s.gate, up: s.up, into: s.hidden, count: config.feedForwardLength)
                try encoder.checkpoint(CaptureName.feedForwardActivation(index), s.hidden, count: config.feedForwardLength)
                try encoder.gemv(dense.down, x: s.hidden, into: s.projected)
            } else {
                guard let router = layer.router, let gateExperts = layer.gateExperts, let upExperts = layer.upExperts,
                      let downExperts = layer.downExperts else {
                    throw MetalError.commandFailed("the layer has neither a dense nor a mixture-of-experts feed-forward")
                }
                guard let routerLogits = s.routerLogits, let idsBuffer = s.expertIDs, let weightsBuffer = s.expertWeights,
                      let expertHidden = s.expertHidden, let expertOutput = s.expertOutput else {
                    throw MetalError.commandFailed("the mixture-of-experts scratch buffers are missing")
                }
                let used = config.expertUsedCount
                let width = config.expertFeedForwardLength
                let idsOffset = index * used * MemoryLayout<UInt32>.stride
                try encoder.gemv(router, x: s.xn, into: routerLogits)
                encoder.moeRouterTopK(
                    logits: routerLogits, ids: idsBuffer, idsOffset: idsOffset, weights: weightsBuffer,
                    weightsOffset: idsOffset, expertCount: config.expertCount, usedCount: used,
                    renormalize: config.renormalizeExpertWeights, scale: config.expertWeightsScale)
                try encoder.checkpointIDs(CaptureName.moeTopK(index), idsBuffer, offset: idsOffset, count: used)
                try encoder.checkpoint(CaptureName.moeWeights(index), weightsBuffer, byteOffset: idsOffset, count: used)
                func slabBytes(_ weight: WeightBinding, rowsPerExpert: Int) throws -> Int {
                    guard let rowBytes = weight.type.rowByteCount(columns: weight.columns) else {
                        throw MetalError.invalidArgument("\(weight.columns) columns is not a whole number of \(weight.type.name) blocks")
                    }
                    return rowBytes * rowsPerExpert
                }
                let gateSlab = try slabBytes(gateExperts, rowsPerExpert: width)
                let upSlab = try slabBytes(upExperts, rowsPerExpert: width)
                let downSlab = try slabBytes(downExperts, rowsPerExpert: embeddingWidth)
                for slot in 0..<used {
                    let hiddenOffset = slot * width * MemoryLayout<Float>.stride
                    let outputOffset = slot * embeddingWidth * MemoryLayout<Float>.stride
                    try encoder.gemvExperts(
                        gateExperts, x: s.xn, xOffset: 0, into: s.gate, yOffset: 0, ids: idsBuffer,
                        idsOffset: idsOffset, slot: slot, slabBytes: gateSlab, rowsPerExpert: width)
                    try encoder.gemvExperts(
                        upExperts, x: s.xn, xOffset: 0, into: s.up, yOffset: 0, ids: idsBuffer,
                        idsOffset: idsOffset, slot: slot, slabBytes: upSlab, rowsPerExpert: width)
                    encoder.swiglu(gate: s.gate, up: s.up, into: expertHidden, outOffset: hiddenOffset, count: width)
                    try encoder.gemvExperts(
                        downExperts, x: expertHidden, xOffset: hiddenOffset, into: expertOutput, yOffset: outputOffset,
                        ids: idsBuffer, idsOffset: idsOffset, slot: slot, slabBytes: downSlab,
                        rowsPerExpert: embeddingWidth)
                }
                encoder.moeCombine(
                    expertOutputs: expertOutput, weights: weightsBuffer, weightsOffset: idsOffset,
                    usedCount: used, count: embeddingWidth, into: s.projected)
                try encoder.checkpoint(CaptureName.moeOutput(index), s.projected, count: embeddingWidth)
            }
            encoder.addResidual(s.x, s.projected, count: embeddingWidth)
            try encoder.checkpoint(CaptureName.layerOutput(index), s.x, count: embeddingWidth)
        }

        encoder.rmsNorm(s.x, weight: outputNorm, into: s.xn, epsilon: epsilon)
        try encoder.checkpoint(CaptureName.finalNorm, s.xn, count: embeddingWidth)
        try encoder.gemv(head, x: s.xn, into: s.logits)
        try encoder.checkpoint(CaptureName.logits, s.logits, count: vocabularySize)
    }
}
