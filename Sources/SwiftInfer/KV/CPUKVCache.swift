// CPUKVCache: the keys and values of every position already processed, so that a new token reads them instead of
// recomputing them.
//
// Course: P022 (preallocate and append), P023 (append, then attend), P040 (the decode step). Plan section 7.6.
//
// Invariants, each with a test:
//   - The two stores are allocated once, at the exact size the layout derives, and never grow.
//   - Each layer has its own count, and positions are appended in order: layer l accepts position `count(l)` and no other.
//   - Everything is checked before anything is written (P022: "validate both K and V before mutating either store"), so a
//     rejected append leaves the cache exactly as it was.
//   - K is stored after RoPE and V as projected. The current token is appended before attention runs, so it attends to itself.
//   - Rolling back is cheap: `truncate(to:)` only lowers the counts. The old values stay in memory but can never be read,
//     because attention reads positions below the count and an append overwrites the slot before the count passes it.
//
// "Length" is the number of positions every layer holds. Between two decode steps all layers agree; inside a step the layers
// that have run are one ahead, and `length` is the smaller count.

public struct CPUKVCache: Sendable {
    public let layout: KVLayout
    /// `layout.elementCount` Float32 values each, laid out as `layout.offset(layer:head:position:)` says.
    public private(set) var keys: [Float]
    public private(set) var values: [Float]
    /// Positions stored so far, per layer.
    public private(set) var counts: [Int]

    public init(layout: KVLayout) {
        self.layout = layout
        keys = [Float](repeating: 0, count: layout.elementCount)
        values = [Float](repeating: 0, count: layout.elementCount)
        counts = [Int](repeating: 0, count: layout.layerCount)
    }

    /// Positions that every layer holds.
    public var length: Int { counts.min() ?? 0 }

    /// Bytes held by the two stores.
    public var allocatedBytes: Int { (keys.count + values.count) * KVLayout.bytesPerElement }

    /// Stores the key and the value of one new position of one layer.
    ///
    /// - Parameters:
    ///   - key: `headCount * headDimension` features, heads one after another, already rotated by RoPE.
    ///   - value: the same shape, as projected.
    public mutating func append(layer: Int, position: Int, key: [Float], value: [Float]) throws {
        guard (0..<layout.layerCount).contains(layer) else {
            throw KVCacheError.layerOutOfRange(layer, layerCount: layout.layerCount)
        }
        guard position == counts[layer] else {
            throw KVCacheError.positionNotSequential(layer: layer, expected: counts[layer], got: position)
        }
        guard position < layout.capacity else {
            throw KVCacheError.capacityExceeded(position: position, capacity: layout.capacity)
        }
        let width = layout.headCount * layout.headDimension
        guard key.count == width else { throw KVCacheError.wrongVectorLength(what: "key", expected: width, actual: key.count) }
        guard value.count == width else { throw KVCacheError.wrongVectorLength(what: "value", expected: width, actual: value.count) }

        // All checks passed: from here on nothing can fail.
        let size = layout.headDimension
        for head in 0..<layout.headCount {
            let destination = layout.offset(layer: layer, head: head, position: position)
            for feature in 0..<size {
                keys[destination + feature] = key[head * size + feature]
                values[destination + feature] = value[head * size + feature]
            }
        }
        counts[layer] = position + 1
    }

    /// Forgets every position from `length` on, in all layers. It can only cut back, never extend. It also repairs a step
    /// that failed half way: the layers that had run are one position ahead, `self.length` is the smaller count, and cutting
    /// back to the length the step started with makes all layers agree again.
    public mutating func truncate(to length: Int) throws {
        guard length >= 0, length <= self.length else {
            throw KVCacheError.invalidTruncation(requested: length, length: self.length)
        }
        for layer in counts.indices { counts[layer] = length }
    }
}
