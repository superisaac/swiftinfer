// ModelWeights: the tensors of a dense decoder, found by name and checked against the configuration.
//
// Course: P035 (the block's weight shapes, "orientation is never inferred from equal dimensions"), P036 (every tensor is
// untrusted until its shape and type are checked), P013 (the embedding and a tied output head). Plan section 7.4, Appendix B.
//
// Nothing is copied. A matrix stays a `TensorInfo` that points into the memory-mapped file, in its stored format (plan D2),
// and is decoded row by row when a kernel needs it. Only the small F32 norm vectors are read into arrays.
//
// Dims are checked exactly, with the first dimension as the contiguous one (plan C1): `attn_k` of SmolLM2 is `[576, 192]`,
// 192 rows of 576 weights, which is the course's `[out, in]` layout read from memory. A square matrix cannot reveal a
// transposition by its shape, which is why the real model is compared with llama.cpp and not only checked for shape.
//
// Tied head (plan C9): a file without `output.weight` reuses `token_embd.weight` as the output matrix.
//
// Every tensor of the file must be consumed. A tensor this model does not use (a bias, a table of RoPE frequencies) is an
// error: llama.cpp would apply it, so ignoring it would run a different model.

/// The dense feed-forward of a `llama` block: `silu(gate · x) * (up · x)`, then `down` (plan 7.7).
public struct DenseFeedForward: Sendable {
    /// `[embedding, feedForwardLength]`.
    public let gate: TensorInfo
    public let up: TensorInfo
    /// `[feedForwardLength, embedding]`.
    public let down: TensorInfo
}

/// The mixture of experts of an `olmoe` block (plan 4.4 and 7.7): a router over every expert, then `expertUsedCount` expert FFNs.
public struct MoEFeedForward: Sendable {
    /// `[embedding, expertCount]`, F32.
    public let router: TensorInfo
    /// `[embedding, expertWidth, expertCount]`.
    public let gateExperts: TensorInfo
    public let upExperts: TensorInfo
    /// `[expertWidth, embedding, expertCount]`.
    public let downExperts: TensorInfo
}

public enum FeedForwardWeights: Sendable {
    case dense(DenseFeedForward)
    case moe(MoEFeedForward)
}

/// The tensors of one decoder block.
public struct LayerWeights: Sendable {
    public let attentionNorm: [Float]
    /// `[embedding, headCount * headDimension]`: one row per query feature.
    public let query: TensorInfo
    /// `[embedding, headCountKV * headDimension]`.
    public let key: TensorInfo
    public let value: TensorInfo
    /// `[headCount * headDimension, embedding]`.
    public let output: TensorInfo
    /// QK-norm weights, whole vector (plan C7). nil for `llama`; both present for `olmoe`.
    public let queryNorm: [Float]?
    public let keyNorm: [Float]?
    public let feedForwardNorm: [Float]
    public let feedForward: FeedForwardWeights

    public var dense: DenseFeedForward? {
        if case .dense(let weights) = feedForward { return weights }
        return nil
    }

    public var moe: MoEFeedForward? {
        if case .moe(let weights) = feedForward { return weights }
        return nil
    }

    public init(
        attentionNorm: [Float], query: TensorInfo, key: TensorInfo, value: TensorInfo, output: TensorInfo,
        queryNorm: [Float]? = nil, keyNorm: [Float]? = nil, feedForwardNorm: [Float], feedForward: FeedForwardWeights
    ) {
        self.attentionNorm = attentionNorm
        self.query = query
        self.key = key
        self.value = value
        self.output = output
        self.queryNorm = queryNorm
        self.keyNorm = keyNorm
        self.feedForwardNorm = feedForwardNorm
        self.feedForward = feedForward
    }
}

public final class ModelWeights: Sendable {
    /// The mapped file. The tensors below point into it, so it must stay alive as long as they are used.
    public let file: GGUFFile
    public let config: ModelConfig
    /// `[embedding, vocabularySize]`.
    public let tokenEmbedding: TensorInfo
    public let outputNorm: [Float]
    /// The matrix that turns the final hidden state into logits: `output.weight`, or `token_embd.weight` when the head is tied.
    public let outputProjection: TensorInfo
    public let layers: [LayerWeights]

    public var vocabularySize: Int { tokenEmbedding.rows }
    /// True when the file has no `output.weight` (plan C9).
    public var outputIsTied: Bool { outputProjection.name == tokenEmbedding.name }

    public convenience init(file: GGUFFile) throws {
        try self.init(file: file, config: try ModelConfig(file: file))
    }

    public init(file: GGUFFile, config: ModelConfig) throws {
        let embedding = config.embeddingLength
        var consumed = Set<String>()

        func tensor(_ name: String) throws -> TensorInfo {
            guard let found = file.tensor(named: name) else { throw ModelError.missingTensor(name) }
            consumed.insert(name)
            return found
        }
        /// A weight matrix: exact dims `[columns, rows]`, in a format this build can decode.
        func matrix(_ name: String, columns: Int, rows: Int) throws -> TensorInfo {
            let found = try tensor(name)
            guard found.dims == [columns, rows] else {
                throw ModelError.wrongTensorShape(name: name, expected: [columns, rows], actual: found.dims)
            }
            guard found.type.hasCPUDecoder else { throw ModelError.unsupportedTensorType(name: name, type: found.type) }
            return found
        }
        /// A norm weight: F32, `[count]`, read into an array.
        func vector(_ name: String, count: Int) throws -> [Float] {
            let found = try tensor(name)
            guard found.dims == [count] else {
                throw ModelError.wrongTensorShape(name: name, expected: [count], actual: found.dims)
            }
            guard found.type == .f32 else { throw ModelError.wrongTensorType(name: name, expected: "F32", actual: found.type) }
            let values = try file.dequantizeRow(0, of: found)
            guard values.allSatisfy(\.isFinite) else { throw ModelError.nonFiniteValues(tensor: name) }
            return values
        }

        // The embedding fixes the vocabulary size; everything else is checked against the configuration.
        let embeddingTensor = try tensor("token_embd.weight")
        guard embeddingTensor.dims.count == 2, embeddingTensor.dims[0] == embedding else {
            // The vocabulary size is what the file says, so only the first dimension can be wrong. 0 stands for "any".
            throw ModelError.wrongTensorShape(name: "token_embd.weight", expected: [embedding, 0], actual: embeddingTensor.dims)
        }
        guard embeddingTensor.type.hasCPUDecoder else {
            throw ModelError.unsupportedTensorType(name: "token_embd.weight", type: embeddingTensor.type)
        }
        let vocabulary = embeddingTensor.rows
        let vocabularyKey = config.architecture + ".vocab_size"
        if let stored = file[vocabularyKey] {
            guard let count = stored.integer else { throw ModelError.wrongType(key: vocabularyKey, expected: "an integer") }
            guard count == vocabulary else {
                throw ModelError.invalidValue(
                    key: vocabularyKey, value: String(count), reason: "the embedding matrix has \(vocabulary) rows")
            }
        }

        let outputNorm = try vector("output_norm.weight", count: embedding)
        // No `output.weight`: the head is tied to the embedding (C9). One that is present must have the embedding's shape.
        let outputProjection: TensorInfo
        if file.tensor(named: "output.weight") == nil {
            outputProjection = embeddingTensor
        } else {
            outputProjection = try matrix("output.weight", columns: embedding, rows: vocabulary)
        }

        /// A 3-D expert tensor: exact dims `[columns, rows, experts]`, decodable. Its rows are one slab after another (C2).
        func experts(_ name: String, columns: Int, rows: Int, count: Int) throws -> TensorInfo {
            let found = try tensor(name)
            guard found.dims == [columns, rows, count] else {
                throw ModelError.wrongTensorShape(name: name, expected: [columns, rows, count], actual: found.dims)
            }
            guard found.type.hasCPUDecoder else { throw ModelError.unsupportedTensorType(name: name, type: found.type) }
            return found
        }

        var layers: [LayerWeights] = []
        for block in 0..<config.blockCount {
            let prefix = "blk.\(block)."
            // The order here is the order a truncated file meets the tensors, and a test names the first missing one.
            let attentionNorm = try vector(prefix + "attn_norm.weight", count: embedding)
            let query = try matrix(prefix + "attn_q.weight", columns: embedding, rows: config.queryWidth)
            let key = try matrix(prefix + "attn_k.weight", columns: embedding, rows: config.keyValueWidth)
            let value = try matrix(prefix + "attn_v.weight", columns: embedding, rows: config.keyValueWidth)
            let output = try matrix(prefix + "attn_output.weight", columns: config.queryWidth, rows: embedding)
            let queryNorm = config.spec.qkNorm == .wholeVector ? try vector(prefix + "attn_q_norm.weight", count: config.queryWidth) : nil
            let keyNorm = config.spec.qkNorm == .wholeVector ? try vector(prefix + "attn_k_norm.weight", count: config.keyValueWidth) : nil
            let feedForwardNorm = try vector(prefix + "ffn_norm.weight", count: embedding)
            let feedForward: FeedForwardWeights
            if config.isMoE {
                // The router is F32 in llama.cpp's MoE graph (Appendix B); a quantized one would change the probabilities.
                let router = try matrix(prefix + "ffn_gate_inp.weight", columns: embedding, rows: config.expertCount)
                guard router.type == .f32 else {
                    throw ModelError.wrongTensorType(name: router.name, expected: "F32", actual: router.type)
                }
                feedForward = .moe(MoEFeedForward(
                    router: router,
                    gateExperts: try experts(prefix + "ffn_gate_exps.weight", columns: embedding,
                                             rows: config.expertFeedForwardLength, count: config.expertCount),
                    upExperts: try experts(prefix + "ffn_up_exps.weight", columns: embedding,
                                           rows: config.expertFeedForwardLength, count: config.expertCount),
                    downExperts: try experts(prefix + "ffn_down_exps.weight", columns: config.expertFeedForwardLength,
                                             rows: embedding, count: config.expertCount)))
            } else {
                feedForward = .dense(DenseFeedForward(
                    gate: try matrix(prefix + "ffn_gate.weight", columns: embedding, rows: config.feedForwardLength),
                    up: try matrix(prefix + "ffn_up.weight", columns: embedding, rows: config.feedForwardLength),
                    down: try matrix(prefix + "ffn_down.weight", columns: config.feedForwardLength, rows: embedding)))
            }
            layers.append(LayerWeights(
                attentionNorm: attentionNorm, query: query, key: key, value: value, output: output,
                queryNorm: queryNorm, keyNorm: keyNorm, feedForwardNorm: feedForwardNorm, feedForward: feedForward))
        }

        // Every tensor must have been used. The first leftover in file order is named.
        if let leftover = file.tensors.first(where: { !consumed.contains($0.name) }) {
            throw ModelError.unexpectedTensor(leftover.name)
        }

        self.file = file
        self.config = config
        self.tokenEmbedding = embeddingTensor
        self.outputNorm = outputNorm
        self.outputProjection = outputProjection
        self.layers = layers
    }

    /// The parts, taken as they are and not checked. It exists for tests: a file that passes the checks above cannot make a
    /// step fail half way, so a test that wants a model with a deliberate fault (a matrix of the wrong width in one layer)
    /// builds it from parts of a valid one. Nothing in the library calls this.
    init(file: GGUFFile, config: ModelConfig, tokenEmbedding: TensorInfo, outputNorm: [Float], outputProjection: TensorInfo,
         layers: [LayerWeights]) {
        self.file = file
        self.config = config
        self.tokenEmbedding = tokenEmbedding
        self.outputNorm = outputNorm
        self.outputProjection = outputProjection
        self.layers = layers
    }
}
