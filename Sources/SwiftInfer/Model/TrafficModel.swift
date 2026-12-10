// TrafficModel: what one decode step reads from memory, worked out from the sizes of the tensors (plan section 10; course P044, P047).
//
// Decoding one token at batch size 1 reads every weight once and does very little arithmetic with it, so the speed limit is
// memory bandwidth: tokens per second can be at most bandwidth divided by the bytes read per token. These byte counts are
// MODELED, sums of sizes in the file's tensor directory, and are never measurements. Any report that prints them says so.
//
// A step reads:
//   - every weight matrix of every layer, once (query, key, value, output, gate, up, down);
//   - the output matrix once: the whole embedding matrix when the head is tied (C9), which is why a small model with a large
//     vocabulary spends a fifth of its traffic on the last layer;
//   - the norm vectors, and one row of the embedding table;
//   - the keys and values of every cached position, in every layer: this term grows with the context.
// It does not count the activations (a few hundred kilobytes that stay in cache), nor the writes of one new position.

public struct TrafficModel: Sendable {
    /// Bytes of weights one step reads.
    public let weightBytes: Int
    /// What each cached position adds to the bytes of a step: keys and values of every layer, in Float32.
    public let kvBytesPerPosition: Int

    /// The bytes one step reads when `contextLength` positions are cached (the new one included).
    public func bytesPerToken(contextLength: Int) -> Int {
        weightBytes + kvBytesPerPosition * contextLength
    }

    /// Bytes read from the KV cache by the steps at `positions`: each step reads the keys and values of every visible position,
    /// `position + 1` of them. This is O(T²) in total for a run of T steps without reuse, and O(T) with it (M6's ablation).
    public func kvBytesRead(positions: some Sequence<Int>) -> Int {
        positions.reduce(0) { $0 + kvBytesPerPosition * ($1 + 1) }
    }

    /// Bytes read from the KV cache by one run that starts from an empty cache and feeds `tokens` tokens one at a time:
    /// `1 + 2 + ... + tokens` positions. The ablation pays this once for the prompt and again for every generated token.
    public func kvBytesReadFromScratch(_ tokens: Int) -> Int {
        guard tokens > 0 else { return 0 }
        return kvBytesPerPosition * tokens * (tokens + 1) / 2
    }

    init(weights: ModelWeights) {
        let config = weights.config
        var total = 0
        for layer in weights.layers {
            for matrix in [layer.query, layer.key, layer.value, layer.output] { total += matrix.byteCount }
            total += (layer.attentionNorm.count + layer.feedForwardNorm.count) * MemoryLayout<Float>.stride
            total += ((layer.queryNorm?.count ?? 0) + (layer.keyNorm?.count ?? 0)) * MemoryLayout<Float>.stride
            switch layer.feedForward {
            case .dense(let dense):
                total += dense.gate.byteCount + dense.up.byteCount + dense.down.byteCount
            case .moe(let moe):
                // A token reads the router and only the experts it was routed to (plan 4.4 and section 10).
                total += moe.router.byteCount
                let expertBytes = moe.gateExperts.byteCount + moe.upExperts.byteCount + moe.downExperts.byteCount
                total += expertBytes * config.expertUsedCount / config.expertCount
            }
        }
        total += weights.outputNorm.count * MemoryLayout<Float>.stride
        total += weights.outputProjection.byteCount
        total += weights.tokenEmbedding.rowByteCount
        weightBytes = total
        kvBytesPerPosition = 2 * config.blockCount * config.headCountKV * config.headDimension * KVLayout.bytesPerElement
    }
}

extension ModelWeights {
    public var trafficModel: TrafficModel { TrafficModel(weights: self) }
}
