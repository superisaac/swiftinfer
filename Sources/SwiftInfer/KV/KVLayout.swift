// KVLayout: how the keys and values of every layer, head and position are laid out in memory, and what that costs.
//
// Course: P022 (preallocate, derive offsets, compute the budget before decode starts), P024 (the layout is a choice to be
// measured), P018 (the cache holds key/value heads, not query heads). Plan section 7.6.
//
//   keys and values:  [slot][layer][kvHead][position][headDim]  Float32, `capacity` positions reserved per layer and head
//
// A slot is one independent sequence (M13, batching): its own run of positions 0..<capacity in every layer, so sequences that are
// decoded together never read or write each other's keys. Slot 0 of a one-slot layout is exactly the cache of the earlier
// milestones (`slotCount` defaults to 1, `slotStride` is then never added), and every single-sequence offset below means slot 0.
//
// Head-major order puts all positions of one head next to each other, so the attention kernel reads one head's keys with unit
// stride. The plan asks M6 to justify that choice by measurement against token-major order, so the layout is a parameter and
// nothing else computes an address: changing the layout means changing this file. Both orders keep the same allocation and the
// same budget; only `headStride` and `positionStride` differ, and the kernels receive them as arguments.
//
// The budget is `S · 2 · L · T · Hkv · dh · b` bytes (P022): two stores, K and V, of `b` bytes per element, for `S` slots. For
// SmolLM2 (30 layers, 3 KV heads, 64 features) that is 45 KiB per cached token and slot; OLMoE (16 layers, 16 heads, 128 features)
// needs 256 KiB.

/// The order of the last three indices of a KV cache. Both orders are a bijection onto the same allocation; they differ in which
/// index moves fastest, and so in which reads are unit-stride. Plan 7.6 and course P024.
public enum KVLayoutStyle: String, CaseIterable, Sendable {
    /// `[layer][head][position][feature]`: a head's positions are next to each other, so attention's key/value scan is contiguous.
    case headMajor
    /// `[layer][position][head][feature]`: a position's heads are next to each other, so appending a token writes contiguously.
    case tokenMajor
}

public enum KVCacheError: Error, Equatable, CustomStringConvertible {
    case invalidLayout(String)
    case layerOutOfRange(Int, layerCount: Int)
    /// Positions are appended one at a time, in order (P022): `expected` is the next free position of that layer.
    case positionNotSequential(layer: Int, expected: Int, got: Int)
    case capacityExceeded(position: Int, capacity: Int)
    case wrongVectorLength(what: String, expected: Int, actual: Int)
    case invalidTruncation(requested: Int, length: Int)
    case slotOutOfRange(Int, slotCount: Int)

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
        case .slotOutOfRange(let slot, let count):
            return "slot \(slot) is outside the cache's \(count) slots"
        }
    }
}

public struct KVLayout: Equatable, Sendable {
    public let layerCount: Int
    /// Key/value heads (`Hkv`), not query heads.
    public let headCount: Int
    public let headDimension: Int
    /// Positions reserved per layer and head, in every slot.
    public let capacity: Int
    /// Independent sequences the cache holds (M13). One for everything before batching.
    public let slotCount: Int
    /// Elements in one store (the keys, or the values), all slots together.
    public let elementCount: Int
    public let style: KVLayoutStyle
    /// Elements from one slot to the next: all the layers of one sequence.
    public let slotStride: Int
    /// Elements from one layer to the next: the same in both orders.
    public let layerStride: Int
    /// Elements from one head to the next.
    public let headStride: Int
    /// Elements from one position to the next.
    public let positionStride: Int

    /// Bytes per element: this engine's cache is Float32 (plan D7; an F16 cache is an optional M9 experiment).
    public static let bytesPerElement = MemoryLayout<Float>.size

    public init(
        layerCount: Int, headCount: Int, headDimension: Int, capacity: Int, slotCount: Int = 1, style: KVLayoutStyle = .headMajor
    ) throws {
        for (name, value) in [("layer count", layerCount), ("head count", headCount),
                              ("head dimension", headDimension), ("capacity", capacity), ("slot count", slotCount)] where value < 1 {
            throw KVCacheError.invalidLayout("the \(name) is \(value), but it must be at least 1")
        }
        var elements = 1
        for factor in [slotCount, layerCount, headCount, capacity, headDimension] {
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
        self.slotCount = slotCount
        self.elementCount = elements
        self.style = style
        layerStride = headCount * capacity * headDimension
        slotStride = layerCount * layerStride
        switch style {
        case .headMajor:
            headStride = capacity * headDimension
            positionStride = headDimension
        case .tokenMajor:
            headStride = headDimension
            positionStride = headCount * headDimension
        }
    }

    /// Where the `headDimension` features of one (layer, head, position) start in slot 0, in the keys and in the values alike.
    /// This is the only place that knows the order of the three indices; the kernels get the three strides and use the same sum.
    public func offset(layer: Int, head: Int, position: Int) -> Int {
        layer * layerStride + head * headStride + position * positionStride
    }

    /// The same for any slot: the slot's own run of the stores starts `slotStride` elements after the previous one's.
    public func offset(slot: Int, layer: Int, head: Int, position: Int) -> Int {
        slot * slotStride + offset(layer: layer, head: head, position: position)
    }

    /// Bytes allocated for both stores: `S · 2 · L · T · Hkv · dh · b`. The allocation equals this exactly.
    public var budgetBytes: Int { 2 * elementCount * Self.bytesPerElement }

    /// Bytes that one cached position takes in all layers of one slot: what a longer context costs per token.
    public var bytesPerPosition: Int { 2 * layerCount * headCount * headDimension * Self.bytesPerElement }

    /// Bytes that one slot reserves for both stores: what one more concurrent sequence costs.
    public var bytesPerSlot: Int { budgetBytes / slotCount }
}
