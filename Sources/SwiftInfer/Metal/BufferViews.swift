// Typed views of GPU buffer memory.
//
// The plan allows unsafe pointers in exactly two places: `MappedFile` (M1) and the Metal buffer views here.
// Both rest on the same invariant: the buffer really holds initialized values of the requested type.

import Foundation
import Metal

extension MTLBuffer {
    /// Copies `count` values of `T` out of the buffer.
    /// Invariant: `T` is a plain-data type (Float, UInt32, ...) and the first `count * stride` bytes were
    /// written by the CPU or by a kernel that has finished (we always wait for the command buffer first).
    func read<T>(_ type: T.Type, count: Int, byteOffset: Int = 0) -> [T] {
        precondition(byteOffset >= 0 && byteOffset + count * MemoryLayout<T>.stride <= length, "read past the end of the buffer")
        let pointer = (contents() + byteOffset).bindMemory(to: T.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    /// Copies `values` into the buffer, starting `byteOffset` bytes in. Same invariant as `read`.
    func write<T>(_ values: [T], atByte byteOffset: Int = 0) {
        precondition(byteOffset >= 0 && byteOffset + values.count * MemoryLayout<T>.stride <= length, "write past the end of the buffer")
        values.withUnsafeBytes { source in
            guard let base = source.baseAddress else { return }
            (contents() + byteOffset).copyMemory(from: base, byteCount: source.count)
        }
    }
}
