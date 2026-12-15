// M13 tests, part 1: the KV cache with slots, the batch contract, and the CPU batch model (plan 7.12, decision D18).
//
// A slot is one independent sequence in the cache, and a batch is a list of tokens that may belong to different slots. What these
// tests pin down is the contract everything above relies on: a sequence's logits do not depend on what else is in the batch, a
// slot never reads or writes another's cache, and a batch that is refused or fails leaves every slot as it was.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M13 · KV cache slots and the CPU batch model")
struct BatchBackendTests {
    // MARK: Layout with slots

    @Test("slots are consecutive runs of the same layout: offsets add slot * slotStride, and together they cover the allocation exactly")
    func slotOffsets() throws {
        let layout = try KVLayout(layerCount: 2, headCount: 2, headDimension: 2, capacity: 3, slotCount: 3)
        #expect(layout.slotCount == 3 && layout.elementCount == 72 && layout.slotStride == 24)
        #expect(layout.offset(slot: 0, layer: 1, head: 1, position: 2) == layout.offset(layer: 1, head: 1, position: 2))
        #expect(layout.offset(slot: 2, layer: 0, head: 0, position: 0) == 48)
        var seen = Set<Int>()
        for slot in 0..<3 { for layer in 0..<2 { for head in 0..<2 { for position in 0..<3 { for feature in 0..<2 {
            seen.insert(layout.offset(slot: slot, layer: layer, head: head, position: position) + feature)
        } } } } }
        #expect(seen == Set(0..<72), "every (slot, layer, head, position, feature) has its own element")
    }

    @Test("both orders keep their slots apart, and a one-slot layout is the layout of the earlier milestones")
    func slotsInBothOrders() throws {
        for style in KVLayoutStyle.allCases {
            let one = try KVLayout(layerCount: 2, headCount: 3, headDimension: 4, capacity: 5, style: style)
            let four = try KVLayout(layerCount: 2, headCount: 3, headDimension: 4, capacity: 5, slotCount: 4, style: style)
            #expect(one.slotCount == 1 && one.slotStride == one.elementCount)
            #expect(four.layerStride == one.layerStride && four.headStride == one.headStride && four.positionStride == one.positionStride)
            #expect(four.elementCount == 4 * one.elementCount)
            for position in 0..<5 {
                #expect(four.offset(slot: 3, layer: 1, head: 2, position: position)
                        == 3 * one.elementCount + one.offset(layer: 1, head: 2, position: position))
            }
        }
    }

    @Test("the budget is the slots times one slot's, a position costs what it cost before, and OLMoE with four slots of 4,096 is 4 GiB")
    func slotBudget() throws {
        let one = try KVLayout(layerCount: 30, headCount: 3, headDimension: 64, capacity: 512)
        let eight = try KVLayout(layerCount: 30, headCount: 3, headDimension: 64, capacity: 512, slotCount: 8)
        #expect(eight.budgetBytes == 8 * one.budgetBytes && eight.bytesPerSlot == one.budgetBytes)
        #expect(eight.bytesPerPosition == one.bytesPerPosition && eight.bytesPerPosition == 45 * 1024)
        let olmoe = try KVLayout(layerCount: 16, headCount: 16, headDimension: 128, capacity: 4096, slotCount: 4)
        #expect(olmoe.budgetBytes == 4 << 30 && olmoe.bytesPerSlot == 1 << 30)
    }

    @Test("a layout needs at least one slot, and a size that overflows with slots is refused")
    func slotLayoutErrors() {
        #expect(throws: KVCacheError.invalidLayout("the slot count is 0, but it must be at least 1")) {
            try KVLayout(layerCount: 1, headCount: 1, headDimension: 1, capacity: 1, slotCount: 0)
        }
        #expect(throws: KVCacheError.invalidLayout("the size does not fit in memory")) {
            try KVLayout(layerCount: 1, headCount: 1, headDimension: 1 << 20, capacity: 1 << 20, slotCount: 1 << 30)
        }
    }

    // MARK: The CPU batch model against single-sequence runs

    /// Tiny models that cover the conventions: GQA, MHA, a tied head, quantized weights, partial rotary, and a mixture of experts.
    static let specs: [TinyModelSpec] = [
        TinyModelSpec(),
        TinyModelSpec(matrixType: .q8_0, seed: 4),
        TinyModelSpec(kvHeads: 1, tiedHead: true, seed: 5),
        TinyModelSpec(ropeDimensions: 4, seed: 6),
        TinyModelSpec(blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, seed: 31, experts: 3, expertsUsed: 2, expertFeedForward: 12),
    ]

    @Test("every token's logits equal the single-sequence step's, bit for bit, whatever else is in the batch",
          arguments: BatchBackendTests.specs)
    func batchEqualsSolo(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: false) }
        let model = try CPUBatchModel(weights: weights, capacity: 16, slots: 3)
        let compared = try BatchTesting.run(script, on: model, solo: solo)
        #expect(compared == 9 + 6 + 11)
        for slot in 0..<3 { #expect(try model.cachedLength(slot: slot) == script.sequences[slot].count) }
    }

    @Test("a token that does not ask for logits adds no row, and the tokens that do get exactly the rows they would have", arguments: Array(BatchBackendTests.specs.prefix(2)))
    func onlyWantedRowsComeBack(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        var script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)
        script.onlyLastOfRun = true
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: false) }
        let model = try CPUBatchModel(weights: weights, capacity: 16, slots: 3)
        let compared = try BatchTesting.run(script, on: model, solo: solo)
        let runs = script.plan.reduce(0) { $0 + $1.count }
        #expect(compared == runs, "one row per run of one slot in one batch")
        // The cache is the same either way: the tokens that skipped the head still filled it.
        for slot in 0..<3 { #expect(try model.cachedLength(slot: slot) == script.sequences[slot].count) }
    }

    @Test("slots are isolated: truncating one leaves the others, and the cut slot continues as a fresh run of its shorter prefix")
    func truncationIsPerSlot() throws {
        let spec = TinyModelSpec()
        let weights = try TinyModel(spec).weights()
        let model = try CPUBatchModel(weights: weights, capacity: 12, slots: 2)
        let a = [3, 9, 27, 1, 4, 16], b = [8, 2, 20, 11]
        _ = try model.stepBatch(a.enumerated().map { BatchItem(slot: 0, token: $1, position: $0) })
        _ = try model.stepBatch(b.enumerated().map { BatchItem(slot: 1, token: $1, position: $0) })
        try model.truncateCache(slot: 0, to: 3)
        #expect(try model.cachedLength(slot: 0) == 3 && model.cachedLength(slot: 1) == 4)

        // Slot 0 resumes with other tokens; it must give what a model that only ever saw a[0..<3] and then these gives.
        let tail = [7, 5, 30]
        let resumed = try model.stepBatch(tail.enumerated().map { BatchItem(slot: 0, token: $1, position: 3 + $0) })
        var fresh = try CPUModel(weights: weights, capacity: 12)
        var expected: [[Float]] = []
        for (position, token) in (Array(a.prefix(3)) + tail).enumerated() {
            let logits = try fresh.step(token: token, position: position)
            if position >= 3 { expected.append(logits) }
        }
        #expect(resumed == expected)
        // Slot 1 is unmoved: its next token gives what the solo continuation gives.
        let next = try model.stepBatch([BatchItem(slot: 1, token: 14, position: 4)])
        var soloB = try CPUModel(weights: weights, capacity: 12)
        var last: [Float] = []
        for (position, token) in (b + [14]).enumerated() { last = try soloB.step(token: token, position: position) }
        #expect(next == [last])
    }

    // MARK: Refusals leave no trace

    @Test("a batch is checked as a whole before it runs: each refusal is typed, and no slot has moved afterwards")
    func refusalsAreTypedAndHarmless() throws {
        let spec = TinyModelSpec()
        let weights = try TinyModel(spec).weights()
        let model = try CPUBatchModel(weights: weights, capacity: 4, slots: 2, maxBatchSize: 5)
        _ = try model.stepBatch([BatchItem(slot: 0, token: 1, position: 0), BatchItem(slot: 1, token: 2, position: 0)])

        func refuses(_ items: [BatchItem], _ expected: BatchError, _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
            #expect(throws: expected, "\(what)", sourceLocation: sourceLocation) { try model.stepBatch(items) }
            #expect((try? model.cachedLength(slot: 0)) == 1 && (try? model.cachedLength(slot: 1)) == 1,
                    "\(what): a refused batch moved a slot", sourceLocation: sourceLocation)
        }
        refuses([], .emptyBatch, "an empty batch")
        refuses((0..<6).map { BatchItem(slot: 0, token: 1, position: 1 + $0) }, .tooManyItems(count: 6, maximum: 5), "more than the maximum")
        refuses([BatchItem(slot: 2, token: 1, position: 0)], .slotOutOfRange(slot: 2, slotCount: 2), "a slot that does not exist")
        refuses([BatchItem(slot: -1, token: 1, position: 0)], .slotOutOfRange(slot: -1, slotCount: 2), "a negative slot")
        refuses([BatchItem(slot: 0, token: 1, position: 2)], .positionNotSequential(slot: 0, expected: 1, got: 2), "a gap")
        refuses([BatchItem(slot: 0, token: 1, position: 0)], .positionNotSequential(slot: 0, expected: 1, got: 0), "a position already cached")
        // Inside one batch the second token of a slot continues the first: repeating a position is a gap in the other direction.
        refuses([BatchItem(slot: 1, token: 1, position: 1), BatchItem(slot: 1, token: 2, position: 1)],
                .positionNotSequential(slot: 1, expected: 2, got: 1), "the same position twice in one batch")
        refuses((0..<4).map { BatchItem(slot: 0, token: 1, position: 1 + $0) }, .capacityExceeded(slot: 0, position: 4, capacity: 4),
                "one token past the slot's capacity")
        #expect(throws: ModelError.invalidToken(40, vocabularySize: spec.vocabulary)) {
            try model.stepBatch([BatchItem(slot: 0, token: 40, position: 1)])
        }
        #expect(throws: ModelError.invalidToken(-1, vocabularySize: spec.vocabulary)) {
            try model.stepBatch([BatchItem(slot: 1, token: 3, position: 1), BatchItem(slot: 0, token: -1, position: 1)])
        }
        #expect(try model.cachedLength(slot: 0) == 1 && model.cachedLength(slot: 1) == 1, "an invalid token later in a batch stops it before the first")
        #expect(throws: KVCacheError.slotOutOfRange(5, slotCount: 2)) { try model.cachedLength(slot: 5) }
        #expect(throws: KVCacheError.slotOutOfRange(-1, slotCount: 2)) { try model.truncateCache(slot: -1, to: 0) }
        #expect(throws: KVCacheError.invalidTruncation(requested: 2, length: 1)) { try model.truncateCache(slot: 0, to: 2) }
    }

    @Test("a batch that fails half way is rolled back in every slot it touched: the failing token comes after a good one")
    func failureRollsBackTheWholeBatch() throws {
        // A mixture of experts is the one model whose CPU step can fail on its data: a NaN in the router's logits is a typed error.
        // Token 5's embedding row holds a NaN, so only a batch that reaches that token fails, and the tokens before it have run.
        let spec = TinyModelSpec(blocks: 1, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, seed: 31,
                                 experts: 2, expertsUsed: 1, expertFeedForward: 12)
        let model = TinyModel(spec)
        let file = try model.file { builder in
            builder.editTensor("token_embd.weight") { tensor in
                let nan = Float.nan.bitPattern
                let offset = 5 * spec.embedding * MemoryLayout<Float>.stride
                tensor.data?.replaceSubrange(offset..<offset + 4, with: (0..<4).map { UInt8(truncatingIfNeeded: nan >> (8 * UInt32($0))) })
            }
        }
        let batchModel = try CPUBatchModel(weights: try ModelWeights(file: file), capacity: 8, slots: 2)
        _ = try batchModel.stepBatch([BatchItem(slot: 1, token: 2, position: 0)])
        let failing = [BatchItem(slot: 0, token: 1, position: 0), BatchItem(slot: 1, token: 3, position: 1),
                       BatchItem(slot: 0, token: 5, position: 1)]
        #expect(throws: FormatError.nonFinite(what: "the router logits")) { try batchModel.stepBatch(failing) }
        #expect(try batchModel.cachedLength(slot: 0) == 0 && batchModel.cachedLength(slot: 1) == 1,
                "the tokens that ran before the failure were rolled back, in both slots")
        // And the model works afterwards: the same good tokens, without the bad one, run as if nothing had happened.
        let good = try batchModel.stepBatch([BatchItem(slot: 0, token: 1, position: 0), BatchItem(slot: 1, token: 3, position: 1)])
        #expect(good.count == 2 && good.allSatisfy { $0.allSatisfy(\.isFinite) })
    }

    @Test("--trace-moe sees every token's routes with its own position, whatever the slot")
    func traceSeesEverySlot() throws {
        let spec = TinyModelSpec(blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, seed: 31,
                                 experts: 3, expertsUsed: 2, expertFeedForward: 12)
        let model = try CPUBatchModel(weights: try TinyModel(spec).weights(), capacity: 8, slots: 2)
        var routes: [MoERoute] = []
        model.onMoE = { routes.append($0) }
        _ = try model.stepBatch([BatchItem(slot: 0, token: 1, position: 0), BatchItem(slot: 1, token: 2, position: 0),
                                 BatchItem(slot: 0, token: 3, position: 1)])
        #expect(routes.count == 3 * 2, "two layers per token")
        #expect(routes.map(\.position) == [0, 0, 0, 0, 1, 1])
        #expect(routes.allSatisfy { $0.expertIDs.count == 2 })
    }

    @Test("a CPU batch model's budget is the sum of its slots' allocations")
    func budgetIsTheSumOfTheSlots() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()
        let model = try CPUBatchModel(weights: weights, capacity: 16, slots: 3)
        #expect(model.kvLayout.slotCount == 3 && model.slotCount == 3 && model.capacity == 16)
        let single = try CPUModel(weights: weights, capacity: 16)
        #expect(model.kvLayout.budgetBytes == 3 * single.cache.allocatedBytes)
    }
}
