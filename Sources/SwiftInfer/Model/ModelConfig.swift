// ModelConfig: the hyperparameters of a model, read from a GGUF file's metadata.
//
// Course: P035 (the block's configuration), P036 (validate before use), P018 (grouped-query attention). Plan section 7.4.
//
// Keys read, all prefixed with the architecture name ("llama." for the first target):
//   block_count, context_length, embedding_length, feed_forward_length        required
//   attention.head_count                                                       required
//   attention.head_count_kv                                                    absent means as many as query heads (GGUF spec: plain multi-head attention)
//   attention.key_length                                                       optional: the head dimension, else embedding_length / head_count
//   attention.layer_norm_rms_epsilon                                           required
//   rope.freq_base                                                             required (llama.cpp would silently use 10000)
//   rope.dimension_count                                                       optional: how many features of a head rotate. Absent: the whole head `[assumed]`
//   expert_count, expert_used_count                                            required for an architecture with experts (`olmoe`)
//   expert_feed_forward_length, expert_weights_scale                           optional: the expert width (default feed_forward_length),
//                                                                              and a scale on the top-k weights (default 1)
//
// Missing required keys are errors, not defaults (plan 7.4): a model that runs with a guessed epsilon or RoPE base gives
// fluent text that is slightly wrong, which nothing downstream can detect.
//
// Keys that change the computation and that this engine does not implement are refused when present, not ignored. Their
// names were checked against the strings of the installed libllama (plan 4.1b): rope scaling, logit and residual scales,
// soft-capping. Without that guard a file for another family of `llama`-architecture models would run and be wrong.

public struct ModelConfig: Equatable, Sendable {
    public let spec: ArchSpec
    public let blockCount: Int
    public let contextLength: Int
    public let embeddingLength: Int
    public let feedForwardLength: Int
    /// Query heads.
    public let headCount: Int
    /// Key/value heads. Equal to `headCount` for plain multi-head attention, smaller for GQA (P018).
    public let headCountKV: Int
    public let headDimension: Int
    public let rmsEpsilon: Float
    public let ropeFrequencyBase: Double
    /// The number of features at the start of each head that RoPE rotates; the rest are left alone.
    public let ropeDimensionCount: Int
    /// Experts per layer and how many of them one token uses. 0 for a dense model (plan 4.4).
    public let expertCount: Int
    public let expertUsedCount: Int
    /// The hidden width of one expert's feed-forward; for `olmoe` it equals `feedForwardLength`.
    public let expertFeedForwardLength: Int
    /// `expert_weights_scale`, applied to the top-k weights when it is neither 0 nor 1.
    public let expertWeightsScale: Float
    /// Divide the top-k weights by their sum. `olmoe` does not; the flag lives in the arch spec, not in the file.
    public let renormalizeExpertWeights: Bool

    public var architecture: String { spec.name }
    /// Width of the concatenated query heads.
    public var queryWidth: Int { headCount * headDimension }
    /// Width of the concatenated key (or value) heads: what one token adds to the cache per layer.
    public var keyValueWidth: Int { headCountKV * headDimension }
    /// How many query heads share one key/value head.
    public var groupSize: Int { headCount / headCountKV }

    /// Dimensions are bounded so that products of two of them cannot overflow, whatever a hostile file says.
    private static let limit = 1 << 24

    public init(file: GGUFFile) throws {
        guard let architecture = file["general.architecture"] else { throw ModelError.missingKey("general.architecture") }
        guard let name = architecture.string else {
            throw ModelError.wrongType(key: "general.architecture", expected: "a string")
        }
        let spec = try ArchSpec.named(name)
        let prefix = spec.name + "."

        try Self.refuseUnsupportedFeatures(file, prefix: prefix)

        let blockCount = try Self.dimension(file, prefix + "block_count")
        let contextLength = try Self.dimension(file, prefix + "context_length", maximum: 1 << 31)
        let embeddingLength = try Self.dimension(file, prefix + "embedding_length")
        let feedForwardLength = try Self.dimension(file, prefix + "feed_forward_length")
        let headCount = try Self.dimension(file, prefix + "attention.head_count")
        let headCountKV = try Self.optionalDimension(file, prefix + "attention.head_count_kv") ?? headCount
        guard headCount % headCountKV == 0 else {
            throw ModelError.invalidValue(
                key: prefix + "attention.head_count_kv", value: String(headCountKV),
                reason: "the \(headCount) query heads cannot be shared evenly (each key/value head serves \(headCount)/\(headCountKV) of them)")
        }

        let headDimension: Int
        if let keyLength = try Self.optionalDimension(file, prefix + "attention.key_length") {
            headDimension = keyLength
        } else {
            guard embeddingLength % headCount == 0 else {
                throw ModelError.invalidValue(
                    key: prefix + "embedding_length", value: String(embeddingLength),
                    reason: "it is not a multiple of the head count \(headCount), so the head dimension is not a whole number")
            }
            headDimension = embeddingLength / headCount
        }
        guard headDimension % 2 == 0 else {
            throw ModelError.invalidValue(
                key: prefix + "attention.key_length", value: String(headDimension), reason: "RoPE rotates pairs, so the head dimension must be even")
        }
        // This engine's attention uses one width for keys and values.
        if let valueLength = try Self.optionalDimension(file, prefix + "attention.value_length"), valueLength != headDimension {
            throw ModelError.unsupportedFeature(
                key: prefix + "attention.value_length", detail: "value heads of \(valueLength) features against key heads of \(headDimension)")
        }

        let ropeDimensionCount = try Self.optionalDimension(file, prefix + "rope.dimension_count") ?? headDimension
        guard ropeDimensionCount % 2 == 0, ropeDimensionCount <= headDimension else {
            throw ModelError.invalidValue(
                key: prefix + "rope.dimension_count", value: String(ropeDimensionCount),
                reason: "it must be even and at most the head dimension \(headDimension)")
        }

        let epsilonKey = prefix + "attention.layer_norm_rms_epsilon"
        guard let epsilonValue = file[epsilonKey] else { throw ModelError.missingKey(epsilonKey) }
        guard let epsilon = epsilonValue.float else { throw ModelError.wrongType(key: epsilonKey, expected: "a number") }
        guard epsilon.isFinite, epsilon > 0, epsilon < 1 else {
            throw ModelError.invalidValue(key: epsilonKey, value: String(epsilon), reason: "it must be a small positive number")
        }

        let baseKey = prefix + "rope.freq_base"
        guard let baseValue = file[baseKey] else { throw ModelError.missingKey(baseKey) }
        guard let base = baseValue.float else { throw ModelError.wrongType(key: baseKey, expected: "a number") }
        guard base.isFinite, base > 1 else {
            throw ModelError.invalidValue(key: baseKey, value: String(base), reason: "it must be a finite number above 1")
        }

        self.spec = spec
        self.blockCount = blockCount
        self.contextLength = contextLength
        self.embeddingLength = embeddingLength
        self.feedForwardLength = feedForwardLength
        self.headCount = headCount
        self.headCountKV = headCountKV
        self.headDimension = headDimension
        self.rmsEpsilon = Float(epsilon)
        self.ropeFrequencyBase = base
        self.ropeDimensionCount = ropeDimensionCount

        if spec.hasExperts {
            let count = try Self.dimension(file, prefix + "expert_count")
            let used = try Self.dimension(file, prefix + "expert_used_count")
            guard used <= count else {
                throw ModelError.invalidValue(
                    key: prefix + "expert_used_count", value: String(used), reason: "it is more than the \(count) experts there are")
            }
            let width = try Self.optionalDimension(file, prefix + "expert_feed_forward_length") ?? feedForwardLength
            let scaleKey = prefix + "expert_weights_scale"
            let scale: Float
            if let value = file[scaleKey] {
                guard let number = value.float else { throw ModelError.wrongType(key: scaleKey, expected: "a number") }
                guard number.isFinite, number >= 0 else {
                    throw ModelError.invalidValue(key: scaleKey, value: String(number), reason: "it must be a finite, non-negative number")
                }
                scale = Float(number)
            } else {
                scale = 1
            }
            // llama.cpp's olmoe graph hard-codes norm_w = false; a file that asked for renormalization would be a different model.
            if let value = file[prefix + "expert_weights_norm"] {
                guard let flag = value.boolean else { throw ModelError.wrongType(key: prefix + "expert_weights_norm", expected: "a boolean") }
                guard flag == spec.renormalizeExpertWeights else {
                    throw ModelError.unsupportedFeature(
                        key: prefix + "expert_weights_norm", detail: "the \(spec.name) graph does not renormalize the top-k weights")
                }
            }
            expertCount = count
            expertUsedCount = used
            expertFeedForwardLength = width
            expertWeightsScale = scale
            renormalizeExpertWeights = spec.renormalizeExpertWeights
        } else {
            if file[prefix + "expert_count"] != nil {
                throw ModelError.unsupportedFeature(key: prefix + "expert_count", detail: "a mixture-of-experts feed-forward in a \(spec.name) file")
            }
            expertCount = 0
            expertUsedCount = 0
            expertFeedForwardLength = 0
            expertWeightsScale = 1
            renormalizeExpertWeights = false
        }
    }

    /// True when the feed-forward is a mixture of experts (plan 4.4).
    public var isMoE: Bool { expertCount > 0 }

    // MARK: Reading keys

    private static func optionalDimension(_ file: GGUFFile, _ key: String, maximum: Int = limit) throws -> Int? {
        guard let value = file[key] else { return nil }
        guard let integer = value.integer else { throw ModelError.wrongType(key: key, expected: "an integer") }
        guard integer >= 1, integer <= maximum else {
            throw ModelError.invalidValue(key: key, value: String(integer), reason: "it must be between 1 and \(maximum)")
        }
        return integer
    }

    private static func dimension(_ file: GGUFFile, _ key: String, maximum: Int = limit) throws -> Int {
        guard let value = try optionalDimension(file, key, maximum: maximum) else { throw ModelError.missingKey(key) }
        return value
    }

    // MARK: Features this engine does not implement

    /// Keys that change the computation when present. llama.cpp applies each one; this engine would not.
    private static let unsupportedKeys: [(suffix: String, detail: String)] = [
        ("logit_scale", "scales the output logits"),
        ("residual_scale", "scales the residual stream"),
        ("embedding_scale", "scales the token embeddings"),
        ("attention.scale", "replaces the 1/sqrt(head dimension) attention scale"),
        ("attn_logit_softcapping", "soft-caps the attention scores"),
        ("final_logit_softcapping", "soft-caps the output logits"),
    ]

    private static func refuseUnsupportedFeatures(_ file: GGUFFile, prefix: String) throws {
        for (suffix, detail) in unsupportedKeys where file[prefix + suffix] != nil {
            throw ModelError.unsupportedFeature(key: prefix + suffix, detail: detail)
        }
        if let type = file[prefix + "rope.scaling.type"] {
            guard let name = type.string else { throw ModelError.wrongType(key: prefix + "rope.scaling.type", expected: "a string") }
            guard name == "none" else {
                throw ModelError.unsupportedFeature(key: prefix + "rope.scaling.type", detail: "RoPE scaling '\(name)'")
            }
        }
        if let factor = file[prefix + "rope.scaling.factor"] {
            guard let value = factor.float else { throw ModelError.wrongType(key: prefix + "rope.scaling.factor", expected: "a number") }
            guard value == 1 else {
                throw ModelError.unsupportedFeature(key: prefix + "rope.scaling.factor", detail: "RoPE frequencies scaled by 1/\(value)")
            }
        }
    }
}
