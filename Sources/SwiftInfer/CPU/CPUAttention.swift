// Attention for one new token over the cached keys and values: the CPU oracle of the decode-step attention kernel.
//
// Course: P023 (cached single-token attention), P018 (GQA), P016 (the scaled dot-product and the softmax over visible keys).
// Plan sections 7.6 and C13.
//
// For query head `h` and cached position `t` up to and including the current token:
//
//     score[t] = q[h] · K[t, kvHead(h)] / sqrt(headDimension)
//     weights  = softmax(score)
//     out[h]   = sum over t of weights[t] * V[t, kvHead(h)]
//
// with `kvHead(h) = h / (queryHeads / kvHeads)`, integer division (plan C13). The current token's own K and V must already
// be in the cache, so a token attends to itself: that is "append, then attend" (P023). There is no mask because every
// position in the cache is visible, and the cache holds nothing after the current one.
//
// Sums and the softmax run in Double; the output is Float32 (see CPUKernels.swift).

import Foundation

/// - Parameters:
///   - query: `queryHeadCount * headDimension` features, rotated by RoPE.
///   - visible: how many positions the query attends to, the current token included. At most the layer's cached count.
func cpuAttention(query: [Float], cache: CPUKVCache, layer: Int, visible: Int, queryHeadCount: Int) -> [Float] {
    let layout = cache.layout
    let size = layout.headDimension
    precondition(queryHeadCount > 0 && queryHeadCount % layout.headCount == 0, "attention: query heads must be a multiple of the KV heads")
    precondition(query.count == queryHeadCount * size, "attention: the query does not match the head count")
    precondition((1...cache.counts[layer]).contains(visible), "attention: \(visible) positions are not all cached in layer \(layer)")

    let group = queryHeadCount / layout.headCount
    let scale = 1 / Double(size).squareRoot()
    var output = [Float](repeating: 0, count: queryHeadCount * size)
    var scores = [Double](repeating: 0, count: visible)

    for head in 0..<queryHeadCount {
        let kvHead = head / group
        let queryStart = head * size
        for position in 0..<visible {
            let keyStart = layout.offset(layer: layer, head: kvHead, position: position)
            var dot = 0.0
            for feature in 0..<size { dot += Double(query[queryStart + feature]) * Double(cache.keys[keyStart + feature]) }
            scores[position] = dot * scale
        }
        let weights = cpuSoftmax(scores)
        for feature in 0..<size {
            var total = 0.0
            for position in 0..<visible {
                let valueStart = layout.offset(layer: layer, head: kvHead, position: position)
                total += weights[position] * Double(cache.values[valueStart + feature])
            }
            output[queryStart + feature] = Float(total)
        }
    }
    return output
}
