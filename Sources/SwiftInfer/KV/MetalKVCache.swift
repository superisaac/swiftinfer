// MetalKVCache: the KV cache in GPU memory (course P022, P023; plan section 7.6).
//
// The same layout as the CPU cache, `[layer][kvHead][position][headDim]` in Float32, behind the same `KVLayout`, so the offset
// formula exists once on the Swift side and once in `kv_append` and `attention_decode`, and a test makes them agree. The buffers
// are allocated once, for `capacity` positions. They are shared memory, so the CPU can read them for tests and captures.
//
// One decode step is one command buffer (plan D4), so a step either appends its position to every layer or, if the command
// buffer fails, to none: what the kernels wrote past `length` is unreachable. The cache therefore needs one count, not one per
// layer as on the CPU, and `length` moves only after the command buffer has completed.

import Foundation
import Metal

public final class MetalKVCache {
    public let layout: KVLayout
    public let keys: MTLBuffer
    public let values: MTLBuffer
    /// How many positions are cached.
    public private(set) var length = 0

    public init(layout: KVLayout, context: MetalContext) throws {
        self.layout = layout
        keys = try context.makeBuffer(length: layout.elementCount * KVLayout.bytesPerElement)
        values = try context.makeBuffer(length: layout.elementCount * KVLayout.bytesPerElement)
    }

    /// Bytes allocated for both stores. Equals `layout.budgetBytes` exactly.
    public var allocatedBytes: Int { keys.length + values.length }

    /// Forgets every position from `newLength` on. It can only cut back, as on the CPU.
    public func truncate(to newLength: Int) throws {
        guard newLength >= 0, newLength <= length else {
            throw KVCacheError.invalidTruncation(requested: newLength, length: length)
        }
        length = newLength
    }

    /// Called once a step's command buffer has completed: the position it wrote is now part of the cache.
    func commitAppend() { length += 1 }
}
