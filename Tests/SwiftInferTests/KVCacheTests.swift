// M4 tests, part 3: the KV cache and its invariants (P022, plan section 7.6, verification layer 6).
//
// Every invariant has a test that breaks it: a rejected append must leave the cache exactly as it was, and the budget formula
// must equal the allocated bytes.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · KV cache")
struct KVCacheTests {
    private static func layout(layers: Int = 2, heads: Int = 2, dimension: Int = 2, capacity: Int = 3) throws -> KVLayout {
        try KVLayout(layerCount: layers, headCount: heads, headDimension: dimension, capacity: capacity)
    }

    // MARK: Layout and budget

    @Test("the layout is head-major: [layer][kvHead][position][headDim], and the offsets are a bijection onto the allocation")
    func offsets() throws {
        let layout = try Self.layout()                    // L = 2, Hkv = 2, C = 3, dh = 2: 24 elements per store
        #expect(layout.elementCount == 24)
        // Worked by hand: ((layer * Hkv + head) * C + position) * dh.
        #expect(layout.offset(layer: 0, head: 0, position: 0) == 0)
        #expect(layout.offset(layer: 0, head: 0, position: 1) == 2)              // positions of one head are next to each other
        #expect(layout.offset(layer: 0, head: 1, position: 0) == 6)              // then the next head
        #expect(layout.offset(layer: 1, head: 0, position: 0) == 12)             // then the next layer
        #expect(layout.offset(layer: 0, head: 1, position: 1) == 8)              // token-major order would give 6
        // Every (layer, head, position, feature) has its own element, and together they cover 0..<24 exactly.
        var seen = Set<Int>()
        for layer in 0..<2 { for head in 0..<2 { for position in 0..<3 { for feature in 0..<2 {
            seen.insert(layout.offset(layer: layer, head: head, position: position) + feature)
        } } } }
        #expect(seen == Set(0..<24))
    }

    @Test("token-major is the other order of the same allocation: [layer][position][kvHead][headDim] (P024, M6)")
    func tokenMajorOffsets() throws {
        let headMajor = try Self.layout()
        let tokenMajor = try KVLayout(layerCount: 2, headCount: 2, headDimension: 2, capacity: 3, style: .tokenMajor)
        #expect(tokenMajor.style == .tokenMajor && headMajor.style == .headMajor)
        // Hkv = 2, dh = 2, T = 3: layer stride 12, head stride 2, position stride 4.
        #expect(tokenMajor.offset(layer: 0, head: 0, position: 0) == 0)
        #expect(tokenMajor.offset(layer: 0, head: 1, position: 0) == 2)           // a position's heads are next to each other
        #expect(tokenMajor.offset(layer: 0, head: 0, position: 1) == 4)           // then the next position
        #expect(tokenMajor.offset(layer: 0, head: 1, position: 1) == 6)           // head-major gives 8
        #expect(tokenMajor.offset(layer: 1, head: 0, position: 0) == 12)
        var seen = Set<Int>()
        for layer in 0..<2 { for head in 0..<2 { for position in 0..<3 { for feature in 0..<2 {
            seen.insert(tokenMajor.offset(layer: layer, head: head, position: position) + feature)
        } } } }
        #expect(seen == Set(0..<24))
        // The order chooses addresses, not size: same elements, same budget, same per-position cost.
        #expect(tokenMajor.elementCount == headMajor.elementCount)
        #expect(tokenMajor.budgetBytes == headMajor.budgetBytes)
        #expect(tokenMajor.bytesPerPosition == headMajor.bytesPerPosition)
    }

    @Test("both orders hold the same keys and values, only at different addresses (P024, M6)")
    func layoutOrdersAgree() throws {
        let headMajor = try Self.layout()
        let tokenMajor = try KVLayout(layerCount: 2, headCount: 2, headDimension: 2, capacity: 3, style: .tokenMajor)
        var first = CPUKVCache(layout: headMajor)
        var second = CPUKVCache(layout: tokenMajor)
        for position in 0..<3 {
            let key = (0..<4).map { Float($0 + 10 * position) }
            let value = (0..<4).map { Float(100 + $0 + 10 * position) }
            for layer in 0..<2 {
                try first.append(layer: layer, position: position, key: key, value: value)
                try second.append(layer: layer, position: position, key: key, value: value)
            }
        }
        for layer in 0..<2 { for head in 0..<2 { for position in 0..<3 {
            let a = first.layout.offset(layer: layer, head: head, position: position)
            let b = second.layout.offset(layer: layer, head: head, position: position)
            #expect(Array(first.keys[a..<a + 2]) == Array(second.keys[b..<b + 2]))
            #expect(Array(first.values[a..<a + 2]) == Array(second.values[b..<b + 2]))
        } } }
        #expect(first.allocatedBytes == second.allocatedBytes)
    }

    @Test("the budget is 2 · L · T · Hkv · dh · 4 bytes, and the allocation equals it exactly")
    func budgetEqualsAllocation() throws {
        let layout = try Self.layout()
        #expect(layout.budgetBytes == 2 * 2 * 3 * 2 * 2 * 4)                      // 192 bytes: P022's worked example
        let cache = CPUKVCache(layout: layout)
        #expect(cache.allocatedBytes == layout.budgetBytes)
        #expect(cache.keys.count == layout.elementCount && cache.values.count == layout.elementCount)
        let big = try KVLayout(layerCount: 30, headCount: 3, headDimension: 64, capacity: 512)
        #expect(CPUKVCache(layout: big).allocatedBytes == big.budgetBytes)
    }

    @Test("what one more token costs: SmolLM2 takes 45 KiB, OLMoE 256 KiB (plan 7.6, from the headers of plan 4.2)")
    func bytesPerPosition() throws {
        #expect(try KVLayout(layerCount: 30, headCount: 3, headDimension: 64, capacity: 1).bytesPerPosition == 45 * 1024)
        #expect(try KVLayout(layerCount: 16, headCount: 16, headDimension: 128, capacity: 1).bytesPerPosition == 256 * 1024)
        // 1 GiB for OLMoE at 4,096 positions.
        #expect(try KVLayout(layerCount: 16, headCount: 16, headDimension: 128, capacity: 4096).budgetBytes == 1 << 30)
    }

    @Test("a layout with a zero or negative dimension is refused, and the error names the dimension (not a later, accidental check)")
    func invalidDimensions() {
        // The error is compared whole. A zero dimension also makes the byte count zero, which a later check refuses with another
        // message, so "some KVCacheError" would pass even if the check that names the dimension were gone.
        let names = ["layer count", "head count", "head dimension", "capacity"]
        for (index, name) in names.enumerated() {
            for bad in [0, -1] {
                var sizes = [1, 1, 1, 1]
                sizes[index] = bad
                #expect(throws: KVCacheError.invalidLayout("the \(name) is \(bad), but it must be at least 1"), "\(name) = \(bad)") {
                    try KVLayout(layerCount: sizes[0], headCount: sizes[1], headDimension: sizes[2], capacity: sizes[3])
                }
            }
        }
    }

    @Test("a size that does not fit in an Int is refused, also when the wrapped-around product looks like a believable number")
    func overflowingSizes() throws {
        let tooBig = KVCacheError.invalidLayout("the size does not fit in memory")
        // 2^80 elements: the product wraps to exactly 0, which a "not positive" check would catch by accident.
        #expect(throws: tooBig) { try KVLayout(layerCount: 1 << 20, headCount: 1 << 20, headDimension: 1 << 20, capacity: 1 << 20) }
        // 2^32 · (2^32 + 1) = 2^64 + 2^32 wraps to 2^32: positive, and small enough for its byte count to fit as well.
        // Only the overflow flag can tell that this size is wrong.
        #expect(throws: tooBig) { try KVLayout(layerCount: 1 << 32, headCount: 1, headDimension: 1, capacity: (1 << 32) + 1) }
        // 2^60 elements fit in an Int, but two stores of 4-byte elements take 2^63 bytes, one more than the largest Int.
        #expect(throws: tooBig) { try KVLayout(layerCount: 1, headCount: 1, headDimension: 1 << 30, capacity: 1 << 30) }
        // The largest size that does fit is accepted: 2 · 4 · (2^60 - 2^30) = 2^63 - 2^33 bytes.
        let largest = try KVLayout(layerCount: 1, headCount: 1, headDimension: (1 << 30) - 1, capacity: 1 << 30)
        #expect(largest.budgetBytes == 8 * ((1 << 60) - (1 << 30)))
    }

    // MARK: Appending

    @Test("an appended key and value land at the offsets the layout gives, head by head")
    func appendWritesWhereTheLayoutSays() throws {
        let layout = try Self.layout()
        var cache = CPUKVCache(layout: layout)
        // Heads one after another: head 0 gets [1, 2], head 1 gets [3, 4].
        try cache.append(layer: 1, position: 0, key: [1, 2, 3, 4], value: [5, 6, 7, 8])
        #expect(Array(cache.keys[layout.offset(layer: 1, head: 0, position: 0)...].prefix(2)) == [1, 2])
        #expect(Array(cache.keys[layout.offset(layer: 1, head: 1, position: 0)...].prefix(2)) == [3, 4])
        #expect(Array(cache.values[layout.offset(layer: 1, head: 0, position: 0)...].prefix(2)) == [5, 6])
        #expect(Array(cache.values[layout.offset(layer: 1, head: 1, position: 0)...].prefix(2)) == [7, 8])
        try cache.append(layer: 1, position: 1, key: [9, 10, 11, 12], value: [0, 0, 0, 0])
        #expect(Array(cache.keys[layout.offset(layer: 1, head: 1, position: 1)...].prefix(2)) == [11, 12])
        #expect(cache.counts == [0, 2])
    }

    @Test("layers keep their own counts: appending to one changes no other, and `length` is the smaller count")
    func layerIsolation() throws {
        var cache = CPUKVCache(layout: try Self.layout())
        try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        #expect(cache.counts == [1, 0])
        #expect(cache.length == 0, "a position is complete only when every layer holds it")
        try cache.append(layer: 1, position: 0, key: [2, 2, 2, 2], value: [2, 2, 2, 2])
        #expect(cache.length == 1)
    }

    /// The cache, as comparable values, to prove that a failed call changed nothing.
    private func snapshot(_ cache: CPUKVCache) -> ([Float], [Float], [Int]) { (cache.keys, cache.values, cache.counts) }

    @Test("a position that is not the next one is refused, and the cache is exactly as before")
    func positionsAreSequential() throws {
        var cache = CPUKVCache(layout: try Self.layout())
        try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        let before = snapshot(cache)
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 1, got: 2)) {
            try cache.append(layer: 0, position: 2, key: [9, 9, 9, 9], value: [9, 9, 9, 9])
        }
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 1, got: 0)) {
            try cache.append(layer: 0, position: 0, key: [9, 9, 9, 9], value: [9, 9, 9, 9])
        }
        #expect(throws: KVCacheError.positionNotSequential(layer: 1, expected: 0, got: 1)) {
            try cache.append(layer: 1, position: 1, key: [9, 9, 9, 9], value: [9, 9, 9, 9])
        }
        #expect(snapshot(cache) == before)
    }

    @Test("capacity is checked before anything is written: the position after the last one is refused and changes nothing")
    func capacityIsEnforced() throws {
        var cache = CPUKVCache(layout: try Self.layout(layers: 1, capacity: 2))
        for position in 0..<2 { try cache.append(layer: 0, position: position, key: [1, 1, 1, 1], value: [1, 1, 1, 1]) }
        let before = snapshot(cache)
        #expect(throws: KVCacheError.capacityExceeded(position: 2, capacity: 2)) {
            try cache.append(layer: 0, position: 2, key: [9, 9, 9, 9], value: [9, 9, 9, 9])
        }
        #expect(snapshot(cache) == before)
    }

    @Test("a key or value of the wrong length, or a layer that does not exist, is refused with nothing written (P022: validate both)")
    func shapesAreChecked() throws {
        var cache = CPUKVCache(layout: try Self.layout())
        let before = snapshot(cache)
        #expect(throws: KVCacheError.wrongVectorLength(what: "key", expected: 4, actual: 3)) {
            try cache.append(layer: 0, position: 0, key: [1, 1, 1], value: [1, 1, 1, 1])
        }
        // A good key with a bad value must not leave the key behind.
        #expect(throws: KVCacheError.wrongVectorLength(what: "value", expected: 4, actual: 5)) {
            try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1, 1])
        }
        // Both vectors are checked in both directions. A key that is too long would lose its tail without a word, and a value that
        // is too short would be read past its end.
        #expect(throws: KVCacheError.wrongVectorLength(what: "key", expected: 4, actual: 5)) {
            try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1, 1], value: [1, 1, 1, 1])
        }
        #expect(throws: KVCacheError.wrongVectorLength(what: "value", expected: 4, actual: 3)) {
            try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1])
        }
        #expect(throws: KVCacheError.wrongVectorLength(what: "key", expected: 4, actual: 0)) {
            try cache.append(layer: 0, position: 0, key: [], value: [1, 1, 1, 1])
        }
        #expect(throws: KVCacheError.layerOutOfRange(2, layerCount: 2)) {
            try cache.append(layer: 2, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        }
        #expect(throws: KVCacheError.layerOutOfRange(-1, layerCount: 2)) {
            try cache.append(layer: -1, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        }
        #expect(snapshot(cache) == before)
    }

    // MARK: Rolling back

    @Test("truncation cuts every layer back; the next append overwrites the forgotten slot")
    func truncation() throws {
        let layout = try Self.layout()
        var cache = CPUKVCache(layout: layout)
        for position in 0..<3 {
            for layer in 0..<2 {
                let tag = Float(10 * layer + position)
                try cache.append(layer: layer, position: position, key: [tag, tag, tag, tag], value: [tag, tag, tag, tag])
            }
        }
        #expect(cache.length == 3)
        try cache.truncate(to: 1)
        #expect(cache.counts == [1, 1] && cache.length == 1)
        // The old values are still in memory but unreachable: the next position is 1, and writing it replaces them.
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 1, got: 2)) {
            try cache.append(layer: 0, position: 2, key: [0, 0, 0, 0], value: [0, 0, 0, 0])
        }
        try cache.append(layer: 0, position: 1, key: [99, 99, 99, 99], value: [98, 98, 98, 98])
        #expect(cache.keys[layout.offset(layer: 0, head: 0, position: 1)] == 99)
        try cache.truncate(to: 0)
        #expect(cache.counts == [0, 0])
    }

    @Test("truncation can only cut back: more than is cached, or a negative length, is an error")
    func truncationErrors() throws {
        var cache = CPUKVCache(layout: try Self.layout())
        try cache.append(layer: 0, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        try cache.append(layer: 1, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1])
        #expect(throws: KVCacheError.invalidTruncation(requested: 2, length: 1)) { try cache.truncate(to: 2) }
        #expect(throws: KVCacheError.invalidTruncation(requested: -1, length: 1)) { try cache.truncate(to: -1) }
        try cache.truncate(to: 1)                         // cutting back to the current length is allowed and changes nothing
        #expect(cache.length == 1)
    }

    @Test("after a step that failed half way, cutting back to the length it started with makes every layer agree again")
    func repairAfterPartialStep() throws {
        var cache = CPUKVCache(layout: try Self.layout())
        for layer in 0..<2 { try cache.append(layer: layer, position: 0, key: [1, 1, 1, 1], value: [1, 1, 1, 1]) }
        try cache.append(layer: 0, position: 1, key: [2, 2, 2, 2], value: [2, 2, 2, 2])      // layer 1 never got position 1
        #expect(cache.counts == [2, 1] && cache.length == 1)
        try cache.truncate(to: 1)
        #expect(cache.counts == [1, 1])
    }
}
