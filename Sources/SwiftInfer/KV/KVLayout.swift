// KVLayout: how the keys and values of every layer, head and position are laid out in memory, and what that costs.
//
// Course: P022 (preallocate, derive offsets, compute the budget before decode starts), P024 (the layout is a choice to be
// measured), P018 (the cache holds key/value heads, not query heads). Plan section 7.6.
//
//   keys and values:  [layer][kvHead][position][headDim]  Float32, `capacity` positions reserved per layer and head
//
// Head-major order puts all positions of one head next to each other, so the attention kernel reads one head's keys with unit
// stride. The plan asks M6 to justify that choice by measurement against token-major order, so the layout lives behind
// `offset(layer:head:position:)` and nothing else computes an address: changing the layout means changing this file.
//
// The budget is `2 · L · T · Hkv · dh · b` bytes (P022): two stores, K and V, of `b` bytes per element. For SmolLM2
// (30 layers, 3 KV heads, 64 features) that is 45 KiB per cached token; OLMoE (16 layers, 16 heads, 128 features) needs 256 KiB.

public enum KVCacheError: Error, Equatable, CustomStringConvertible {
    case invalidLayout(String)
    case layerOutOfRange(Int, layerCount: Int)
    /// Positions are appended one at a time, in order (P022): `expected` is the next free position of that layer.
    case positionNotSequential(layer: Int, expected: Int, got: Int)
    case capacityExceeded(position: Int, capacity: Int)
    case wrongVectorLength(what: String, expected: Int, actual: Int)
    case invalidTruncation(requested: Int, length: Int)

    public var description: String {
        switch self {
        case .invalidLayout(let reason):
            return "invalid KV cache layout: \(reason)"
        case .layerOutOfRange(let layer, let count):
            return "layer \(layer) is outside the cache's \(count) layers"
        case .positionNotSequential(let layer, let expected, let got):
            return "layer \(layer) holds positions 0..<\(expected), so the next position is \(expected), not \(got)"
        case .capacityExceeded(let position, let capacity):
            return "position \(position) does not fit: the KV cache holds \(capacity) positions"
        case .wrongVectorLength(let what, let expected, let actual):
            return "the \(what) has \(actual) elements, but the cache stores \(expected) per position and layer"
        case .invalidTruncation(let requested, let length):
            return "cannot truncate to \(requested) positions: the cache holds \(length) (it can only be cut back, never extended)"
        }
    }
}

public struct KVLayout: Equatable, Sendable {
    public let layerCount: Int
    /// Key/value heads (`Hkv`), not query heads.
    public let headCount: Int
    public let headDimension: Int
    /// Positions reserved per layer and head.
    public let capacity: Int
    /// Elements in one store (the keys, or the values).
    public let elementCount: Int

    /// Bytes per element: this engine's cache is Float32 (plan D7; an F16 cache is an optional M9 experiment).
    public static let bytesPerElement = MemoryLayout<Float>.size

    public init(layerCount: Int, headCount: Int, headDimension: Int, capacity: Int) throws {
        for (name, value) in [("layer count", layerCount), ("head count", headCount),
                              ("head dimension", headDimension), ("capacity", capacity)] where value < 1 {
            throw KVCacheError.invalidLayout("the \(name) is \(value), but it must be at least 1")
        }
        var elements = 1
        for factor in [layerCount, headCount, capacity, headDimension] {
            let (product, overflow) = elements.multipliedReportingOverflow(by: factor)
            guard !overflow else { throw KVCacheError.invalidLayout("the size does not fit in memory") }
            elements = product
        }
        // The budget counts both stores, so check that doubling the element count and converting to bytes also fits.
        let (bytes, overflow) = elements.multipliedReportingOverflow(by: 2 * Self.bytesPerElement)
        guard !overflow, bytes > 0 else { throw KVCacheError.invalidLayout("the size does not fit in memory") }
        self.layerCount = layerCount
        self.headCount = headCount
        self.headDimension = headDimension
        self.capacity = capacity
        self.elementCount = elements
    }

    /// Where the `headDimension` features of one (layer, head, position) start, in the keys and in the values alike.
    /// This is the only place that knows the order of the three indices.
    public func offset(layer: Int, head: Int, position: Int) -> Int {
        ((layer * headCount + head) * capacity + position) * headDimension
    }

    /// Bytes allocated for both stores: `2 · L · T · Hkv · dh · b`. The allocation equals this exactly.
    public var budgetBytes: Int { 2 * elementCount * Self.bytesPerElement }

    /// Bytes that one cached position takes in all layers: what a longer context costs per token.
    public var bytesPerPosition: Int { 2 * layerCount * headCount * headDimension * Self.bytesPerElement }
}
