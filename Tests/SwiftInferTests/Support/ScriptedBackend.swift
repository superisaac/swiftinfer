// Test support for M13: a batch backend with no model in it, used by the scheduler tests and the engine host tests.
//
// It predicts a fixed successor for every token, so that every rule of the code above it can be provoked and its batches read. It validates
// batches like the real backends do, records them, and can be made to fail, to block, or to run slowly.

import Foundation
@testable import SwiftInfer

/// A batch backend with no model in it: after a token is run, the logits of its row peak at `successors[token]`, and a token with no
/// entry gets flat logits (so greedy picks token 0). It validates batches like the real backends and records them.
final class ScriptedBatchBackend: BatchDecoderBackend {
    struct Failure: Error, Equatable {}

    let vocabularySize: Int
    let slotCount: Int
    let capacity: Int
    let maxBatchSize: Int
    let successors: [Int: Int]
    private(set) var lengths: [Int]
    private(set) var batches: [[BatchItem]] = []
    /// A batch that holds an item for which this is true fails (the real backends leave every slot as it was).
    var failsOn: ((BatchItem) -> Bool)?
    /// Called at the start of every `stepBatch`, on the thread that calls it, before anything is checked: a test blocks the engine thread
    /// here to hold a step open, or sleeps to make steps slow.
    var beforeStep: (([BatchItem]) -> Void)?

    init(slots: Int, capacity: Int = 64, maxBatchSize: Int = 64, vocabularySize: Int = 266, successors: [Int: Int] = [:]) {
        self.slotCount = slots
        self.capacity = capacity
        self.maxBatchSize = maxBatchSize
        self.vocabularySize = vocabularySize
        self.successors = successors
        lengths = [Int](repeating: 0, count: slots)
    }

    var kvLayout: KVLayout {
        // Not used by the scheduler.
        try! KVLayout(layerCount: 1, headCount: 1, headDimension: 1, capacity: capacity, slotCount: slotCount)
    }

    func cachedLength(slot: Int) throws -> Int {
        guard (0..<slotCount).contains(slot) else { throw KVCacheError.slotOutOfRange(slot, slotCount: slotCount) }
        return lengths[slot]
    }

    func truncateCache(slot: Int, to length: Int) throws {
        guard (0..<slotCount).contains(slot) else { throw KVCacheError.slotOutOfRange(slot, slotCount: slotCount) }
        guard length >= 0, length <= lengths[slot] else { throw KVCacheError.invalidTruncation(requested: length, length: lengths[slot]) }
        lengths[slot] = length
    }

    func stepBatch(_ items: [BatchItem]) throws -> [[Float]] {
        beforeStep?(items)
        try BatchValidation.check(items, lengths: lengths, capacity: capacity, vocabularySize: vocabularySize, maxBatchSize: maxBatchSize)
        if let failsOn, items.contains(where: failsOn) { throw Failure() }
        batches.append(items)
        for item in items { lengths[item.slot] += 1 }
        return items.filter(\.wantsLogits).map { item in
            var logits = [Float](repeating: 0, count: vocabularySize)
            if let next = successors[item.token] { logits[next] = 10 }
            return logits
        }
    }
}
