// CPUModel: the readable reference implementation of one decode step of a dense decoder. It is the oracle that the Metal model
// of M5 is measured against, so it favors clarity and accuracy over speed.
//
// Course: P035 (the decoder block), P040 (one token through all layers), P013 (embedding and the unembedding head),
// P022 and P023 (the cache and append-then-attend). Plan sections 7.5 and 6.2.
//
// One token goes through this, with `x` the residual stream (P035: pre-norm, and neither norm follows its residual add):
//
//     x = embedding row of the token
//     for each layer:
//         n = RMSNorm(x, attn_norm)
//         q, k, v = Wq n, Wk n, Wv n
//         q, k = RoPE(q), RoPE(k)                     at this token's position
//         append k and v to the cache, then a = attention(q, cache)
//         x = x + Wo a
//         n = RMSNorm(x, ffn_norm)
//         x = x + Wdown (silu(Wgate n) * (Wup n))
//     logits = Woutput RMSNorm(x, output_norm)        Woutput is the embedding itself when the head is tied (C9)
//
// The prompt is run through the same step, one token at a time (plan D6), which is also how the cache gets filled.

public struct CPUModel: DecoderBackend {
    public let weights: ModelWeights
    public private(set) var cache: CPUKVCache
    /// `--trace-moe`: called with each layer's routing decision of each token. nil: no tracing and no work beyond the routing.
    public var onMoE: ((MoERoute) -> Void)?

    /// - Parameters:
    ///   - capacity: how many positions the cache reserves. Allocated once, here.
    ///   - layoutStyle: head-major (the default) or token-major; M6's experiment measures both (plan P024).
    public init(weights: ModelWeights, capacity: Int, layoutStyle: KVLayoutStyle = .headMajor) throws {
        let config = weights.config
        cache = CPUKVCache(layout: try KVLayout(
            layerCount: config.blockCount, headCount: config.headCountKV, headDimension: config.headDimension,
            capacity: capacity, style: layoutStyle))
        self.weights = weights
    }

    public var vocabularySize: Int { weights.vocabularySize }
    public var capacity: Int { cache.layout.capacity }
    public var cachedLength: Int { cache.length }

    public mutating func truncateCache(to length: Int) throws {
        try cache.truncate(to: length)
    }

    public mutating func step(token: Int, position: Int) throws -> [Float] {
        try step(token: token, position: position, capture: nil)
    }

    /// Runs one token, and hands every named intermediate to `capture` in the order it is computed (`CaptureName` lists them).
    /// This is the oracle side of the per-layer comparison with the Metal model (course P042); the logits are the same with or
    /// without a closure.
    ///
    /// `computeLogits: false` runs the layers, fills the cache, and stops before the output head: the result is empty. A prompt
    /// token that nobody samples from does not need the biggest matrix of the model (M13: `CPUBatchModel` uses it for the tokens of a
    /// prefill chunk that are not the last).
    public mutating func step(
        token: Int, position: Int, capture: CaptureHandler? = nil, computeLogits: Bool = true
    ) throws -> [Float] {
        let config = weights.config
        let file = weights.file
        /// The name is only built when somebody is listening.
        func note(_ name: @autoclosure () -> String, _ values: [Float]) { capture?(name(), values) }

        // Everything that can be checked is checked before the cache is touched.
        guard (0..<vocabularySize).contains(token) else {
            throw ModelError.invalidToken(token, vocabularySize: vocabularySize)
        }
        guard position == cache.length else {
            throw KVCacheError.positionNotSequential(layer: 0, expected: cache.length, got: position)
        }
        guard position < cache.layout.capacity else {
            throw KVCacheError.capacityExceeded(position: position, capacity: cache.layout.capacity)
        }

        let startLength = cache.length
        do {
            var residual = try file.dequantizeRow(token, of: weights.tokenEmbedding)
            note(CaptureName.embedding, residual)
            let angles = RopeAngles(
                position: position, rotatedFeatures: config.ropeDimensionCount, base: config.ropeFrequencyBase)

            for (index, layer) in weights.layers.enumerated() {
                // Attention
                let attentionInput = cpuRMSNorm(residual, weight: layer.attentionNorm, epsilon: config.rmsEpsilon)
                note(CaptureName.attentionNorm(index), attentionInput)
                var query = try cpuGEMV(layer.query, in: file, x: attentionInput)
                var key = try cpuGEMV(layer.key, in: file, x: attentionInput)
                let value = try cpuGEMV(layer.value, in: file, x: attentionInput)
                if let weight = layer.queryNorm {
                    query = cpuRMSNorm(query, weight: weight, epsilon: config.rmsEpsilon)
                }
                if let weight = layer.keyNorm {
                    key = cpuRMSNorm(key, weight: weight, epsilon: config.rmsEpsilon)
                }
                cpuRope(&query, angles: angles, headCount: config.headCount, headDimension: config.headDimension, style: config.spec.ropeStyle)
                cpuRope(&key, angles: angles, headCount: config.headCountKV, headDimension: config.headDimension, style: config.spec.ropeStyle)
                note(CaptureName.query(index), query)
                note(CaptureName.key(index), key)
                note(CaptureName.value(index), value)
                try cache.append(layer: index, position: position, key: key, value: value)
                let attended = cpuAttention(
                    query: query, cache: cache, layer: index, visible: position + 1, queryHeadCount: config.headCount)
                note(CaptureName.attentionContext(index), attended)
                residual = cpuAdd(residual, try cpuGEMV(layer.output, in: file, x: attended))
                note(CaptureName.attentionResidual(index), residual)

                // Feed-forward
                let feedForwardInput = cpuRMSNorm(residual, weight: layer.feedForwardNorm, epsilon: config.rmsEpsilon)
                note(CaptureName.feedForwardNorm(index), feedForwardInput)
                switch layer.feedForward {
                case .dense(let dense):
                    let gate = try cpuGEMV(dense.gate, in: file, x: feedForwardInput)
                    let up = try cpuGEMV(dense.up, in: file, x: feedForwardInput)
                    let activated = cpuSwiGLU(gate: gate, up: up)
                    note(CaptureName.feedForwardActivation(index), activated)
                    residual = cpuAdd(residual, try cpuGEMV(dense.down, in: file, x: activated))
                case .moe:
                    let (output, route) = try cpuMixtureOfExperts(
                        layer: index, position: position, weights: layer, config: config, file: file, x: feedForwardInput)
                    onMoE?(route)
                    note(CaptureName.moeTopK(index), route.expertIDs.map { Float($0) })
                    note(CaptureName.moeWeights(index), route.weights)
                    note(CaptureName.moeOutput(index), output)
                    residual = cpuAdd(residual, output)
                }
                note(CaptureName.layerOutput(index), residual)
            }

            guard computeLogits else { return [] }
            let finalInput = cpuRMSNorm(residual, weight: weights.outputNorm, epsilon: config.rmsEpsilon)
            note(CaptureName.finalNorm, finalInput)
            let logits = try cpuGEMV(weights.outputProjection, in: file, x: finalInput)
            note(CaptureName.logits, logits)
            return logits
        } catch {
            // A failure half way leaves the layers that had run one position ahead. Cutting back to the length the step
            // started with repairs that, and cannot fail: the length is at most what every layer holds.
            try? cache.truncate(to: startLength)
            throw error
        }
    }
}
