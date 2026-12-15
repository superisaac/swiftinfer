// Test support for M13 (batching): scripted multi-sequence runs and the solo runs they are compared with.
//
// The one property that makes a batch testable is that a sequence's logits do not depend on what else is in the batch. So the
// check is always the same: run several sequences together, in batches of every shape (decode steps, prefill chunks, both at once),
// and compare each token's logits with those of the same sequence run alone through the single-token step.

import Foundation
import Testing
@testable import SwiftInfer

/// Which tokens of which sequence go into which batch. Sequence `i` lives in slot `i`.
struct BatchScript {
    /// The tokens of each sequence.
    var sequences: [[Int]]
    /// Each batch lists `(slot, count)` pairs in the order their items appear: the next `count` unused tokens of that slot.
    var plan: [[(slot: Int, count: Int)]]
    /// Which items ask for logits: all of them, or only the last token of each slot's run in a batch (a prefill chunk's rule).
    var onlyLastOfRun = false

    /// The items of every batch, with positions that continue each slot.
    func batches() -> [[BatchItem]] {
        var used = [Int](repeating: 0, count: sequences.count)
        return plan.map { batch in
            var items: [BatchItem] = []
            for (slot, count) in batch {
                for offset in 0..<count {
                    let index = used[slot]
                    precondition(index < sequences[slot].count, "the script uses more tokens of slot \(slot) than it has")
                    items.append(BatchItem(slot: slot, token: sequences[slot][index], position: index,
                                           wantsLogits: !onlyLastOfRun || offset == count - 1))
                    used[slot] += 1
                }
            }
            return items
        }
    }

    /// Every token of every sequence is used exactly once.
    var isComplete: Bool {
        var used = [Int](repeating: 0, count: sequences.count)
        for batch in plan { for (slot, count) in batch { used[slot] += count } }
        return used == sequences.map(\.count)
    }
}

enum BatchTesting {
    /// The logits of every position of `tokens` through the single-token step of a model that holds nothing else.
    static func soloLogits(weights: ModelWeights, tokens: [Int], gpu: Bool) throws -> [[Float]] {
        if gpu {
            let model = try MetalModel(weights: weights, capacity: tokens.count)
            return try tokens.enumerated().map { try model.step(token: $1, position: $0) }
        }
        var model = try CPUModel(weights: weights, capacity: tokens.count)
        return try tokens.enumerated().map { try model.step(token: $1, position: $0) }
    }

    /// Runs `script` through `backend`, and returns how many rows were compared. Every row must equal the solo row of its
    /// (slot, position): exactly when `tolerance` is nil, else within it.
    @discardableResult
    static func run(
        _ script: BatchScript, on backend: some BatchDecoderBackend, solo: [[[Float]]], tolerance: Double? = nil,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws -> Int {
        precondition(script.isComplete, "the script must use every token once")
        var compared = 0
        for (number, items) in script.batches().enumerated() {
            let rows = try backend.stepBatch(items)
            let wanting = items.filter(\.wantsLogits)
            #expect(rows.count == wanting.count, "batch \(number): \(rows.count) rows for \(wanting.count) items that asked for logits",
                    sourceLocation: sourceLocation)
            guard rows.count == wanting.count else { continue }
            for (item, row) in zip(wanting, rows) {
                let expected = solo[item.slot][item.position]
                if let tolerance {
                    #expect(row.maxDifference(from: expected) <= tolerance,
                            "batch \(number), slot \(item.slot), position \(item.position): differs by \(row.maxDifference(from: expected))",
                            sourceLocation: sourceLocation)
                } else {
                    #expect(row == expected, "batch \(number), slot \(item.slot), position \(item.position): not bit-identical to the solo run",
                            sourceLocation: sourceLocation)
                }
                compared += 1
            }
        }
        return compared
    }

    /// Three sequences of different lengths over a vocabulary of `vocabulary` tokens, for the tiny models.
    static func sequences(vocabulary: Int, lengths: [Int] = [9, 6, 11], seed: UInt64 = 5) -> [[Int]] {
        var random = SplitMix64(seed: seed)
        return lengths.map { length in (0..<length).map { _ in Int(random.next() % UInt64(vocabulary)) } }
    }

    /// Batches of every shape for three sequences of lengths 9, 6 and 11: a prefill chunk alone, two chunks of two slots, a decode
    /// step of all three, two of them in the other order, chunks of two tokens each, and a ragged tail that finishes slots 0 and 2.
    /// Slot 0 uses 4 + 1 + 1 + 2 + 1 = 9 tokens, slot 1 uses 3 + 1 + 2 = 6, and slot 2 uses 5 + 1 + 1 + 2 + 2 = 11.
    static let mixedPlan: [[(slot: Int, count: Int)]] = [
        [(0, 4)],
        [(1, 3), (2, 5)],
        [(0, 1), (1, 1), (2, 1)],
        [(2, 1), (0, 1)],
        [(1, 2), (0, 2), (2, 2)],
        [(0, 1), (2, 2)],
    ]
}
