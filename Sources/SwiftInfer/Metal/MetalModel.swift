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
    private struct BoundLayer {
        let attentionNorm, query, key, value, output, feedForwardNorm, gate, up, down: WeightBinding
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
    public private(set) var lastStepTiming: StepTiming?
    /// How many kernels the last completed step dispatched: the embedding, 16 per layer and the final norm and output matrix, so
    /// 1 + 16 * 30 + 2 = 483 for SmolLM2 (the plan's section 10 guessed about 425).
    public private(set) var lastDispatchCount = 0

    private let kernels: KernelSet
    private let layers: [BoundLayer]
    private let embedding: WeightBinding
    private let outputNorm: WeightBinding
    private let head: WeightBinding

    /// - Parameter capacity: how many positions the cache reserves. At most `StepEncoder.maximumContext`.
    /// - Parameter context: an existing GPU context to share. nil: a new one is made.
    /// - Parameter layoutStyle: head-major (the default) or token-major; M6's experiment measures both (plan P024).
    public init(weights: ModelWeights, capacity: Int, context: MetalContext? = nil, layoutStyle: KVLayoutStyle = .headMajor) throws {
        let config = weights.config
        guard !config.isMoE else {
            throw MetalError.unsupported("the Metal backend does not run mixture-of-experts models yet (M8); use --backend cpu")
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
            guard let dense = layer.dense else {
                throw MetalError.unsupported("the Metal backend does not run mixture-of-experts models yet (M8); use --backend cpu")
            }
            boundLayers.append(BoundLayer(
                attentionNorm: try norm(prefix + "attn_norm.weight"), query: try bound(layer.query), key: try bound(layer.key),
                value: try bound(layer.value), output: try bound(layer.output), feedForwardNorm: try norm(prefix + "ffn_norm.weight"),
                gate: try bound(dense.gate), up: try bound(dense.up), down: try bound(dense.down)))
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
                capacity: capacity, style: layoutStyle),
            context: context)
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
            encoder.rope(s.q, cosines: s.cosines, sines: s.sines, headCount: config.headCount,
                         headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle)
            encoder.rope(s.k, cosines: s.cosines, sines: s.sines, headCount: config.headCountKV,
                         headDimension: config.headDimension, pairs: pairs, style: config.spec.ropeStyle)
            try encoder.checkpoint(CaptureName.query(index), s.q, count: config.queryWidth)
            try encoder.checkpoint(CaptureName.key(index), s.k, count: config.keyValueWidth)
            try encoder.checkpoint(CaptureName.value(index), s.v, count: config.keyValueWidth)
            encoder.kvAppend(key: s.k, value: s.v, cache: cache, layer: index, position: position)
            encoder.attention(query: s.q, cache: cache, layer: index, visible: position + 1, queryHeadCount: config.headCount, into: s.attended)
            try encoder.checkpoint(CaptureName.attentionContext(index), s.attended, count: config.queryWidth)
            try encoder.gemv(layer.output, x: s.attended, into: s.projected)
            encoder.addResidual(s.x, s.projected, count: embeddingWidth)
            try encoder.checkpoint(CaptureName.attentionResidual(index), s.x, count: embeddingWidth)

            // Feed-forward
            encoder.rmsNorm(s.x, weight: layer.feedForwardNorm, into: s.xn, epsilon: epsilon)
            try encoder.checkpoint(CaptureName.feedForwardNorm(index), s.xn, count: embeddingWidth)
            try encoder.gemv(layer.gate, x: s.xn, into: s.gate)
            try encoder.gemv(layer.up, x: s.xn, into: s.up)
            encoder.swiglu(gate: s.gate, up: s.up, into: s.hidden, count: config.feedForwardLength)
            try encoder.checkpoint(CaptureName.feedForwardActivation(index), s.hidden, count: config.feedForwardLength)
            try encoder.gemv(layer.down, x: s.hidden, into: s.projected)
            encoder.addResidual(s.x, s.projected, count: embeddingWidth)
            try encoder.checkpoint(CaptureName.layerOutput(index), s.x, count: embeddingWidth)
        }

        encoder.rmsNorm(s.x, weight: outputNorm, into: s.xn, epsilon: epsilon)
        try encoder.checkpoint(CaptureName.finalNorm, s.xn, count: embeddingWidth)
        try encoder.gemv(head, x: s.xn, into: s.logits)
        try encoder.checkpoint(CaptureName.logits, s.logits, count: vocabularySize)
    }
}
