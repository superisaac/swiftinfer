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

    init(weights: ModelWeights) {
        let config = weights.config
        var total = 0
        for layer in weights.layers {
            for matrix in [layer.query, layer.key, layer.value, layer.output, layer.gate, layer.up, layer.down] { total += matrix.byteCount }
            total += (layer.attentionNorm.count + layer.feedForwardNorm.count) * MemoryLayout<Float>.stride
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
