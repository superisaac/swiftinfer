// MetalKVCache: the KV cache in GPU memory (course P022, P023; plan section 7.6).
//
// The same layout as the CPU cache, `[slot][layer][kvHead][position][headDim]` in Float32, behind the same `KVLayout`, so the offset
// formula exists once on the Swift side and once in `kv_append` and `attention_decode` (and their batch versions), and a test makes
// them agree. The buffers are allocated once, for `slotCount` slots of `capacity` positions. They are shared memory, so the CPU
// can read them for tests and captures.
//
// One decode step is one command buffer (plan D4), so a step either appends its position to every layer or, if the command
// buffer fails, to none: what the kernels wrote past `length` is unreachable. The cache therefore needs one count per slot, not
// one per layer as on the CPU, and a slot's `length` moves only after the command buffer has completed. A batch step (M13)
// advances every slot it touched by the number of that slot's tokens in the batch, and again either all of them or none.
//
// Slot 0 is the cache of the single-sequence path (`step`, `length`, `truncate(to:)`); the other slots are reached through the
// batch step and the `slot:` methods.

import Foundation
import Metal

public final class MetalKVCache {
    public let layout: KVLayout
    public let keys: MTLBuffer
    public let values: MTLBuffer
    /// How many positions each slot holds.
    public private(set) var lengths: [Int]

    public init(layout: KVLayout, context: MetalContext) throws {
        self.layout = layout
        keys = try context.makeBuffer(length: layout.elementCount * KVLayout.bytesPerElement)
        values = try context.makeBuffer(length: layout.elementCount * KVLayout.bytesPerElement)
        lengths = [Int](repeating: 0, count: layout.slotCount)
    }

    /// How many positions slot 0 holds: the whole cache of a model with one sequence.
    public var length: Int { lengths[0] }

    /// Bytes allocated for both stores. Equals `layout.budgetBytes` exactly.
    public var allocatedBytes: Int { keys.length + values.length }

    /// How many positions `slot` holds.
    public func length(slot: Int) throws -> Int {
        try checkSlot(slot)
        return lengths[slot]
    }

    /// Forgets every position of slot 0 from `newLength` on. It can only cut back, as on the CPU.
    public func truncate(to newLength: Int) throws {
        try truncate(slot: 0, to: newLength)
    }

    /// Forgets every position of `slot` from `newLength` on. The other slots are not touched.
    public func truncate(slot: Int, to newLength: Int) throws {
        try checkSlot(slot)
        guard newLength >= 0, newLength <= lengths[slot] else {
            throw KVCacheError.invalidTruncation(requested: newLength, length: lengths[slot])
        }
        lengths[slot] = newLength
    }

    /// Called once a step's command buffer has completed: the position it wrote is now part of slot 0.
    func commitAppend() { lengths[0] += 1 }

    /// Called once a batch step's command buffer has completed: `count` positions were written to `slot`.
    func commitAppend(slot: Int, count: Int) { lengths[slot] += count }

    private func checkSlot(_ slot: Int) throws {
        guard (0..<layout.slotCount).contains(slot) else {
            throw KVCacheError.slotOutOfRange(slot, slotCount: layout.slotCount)
        }
    }
}
