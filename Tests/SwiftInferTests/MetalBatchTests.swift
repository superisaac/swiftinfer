// M13 tests, part 2: the batched step on the GPU (plan 7.12, decision D18; course P045).
//
// The property is the same as on the CPU: a sequence's logits do not depend on what else is in the batch. On the GPU it is stronger
// than a tolerance, because the batch kernels keep every sum in the order of their single-token kernels, so the logits of a row
// are the ones `MetalModel.step` gives for the same sequence *bit for bit*. These tests compare with `==`; the kernels are compared
// one by one in MetalBatchKernelTests, and the CPU batch model gives the tolerance-level check against an independent
// implementation.
//
// What else is pinned down here, because the plan promises it: a batch is ONE command buffer (D4) and costs the same number of
// dispatches whatever its size; a refused batch does no GPU work and leaves every slot as it was; a slot can be cut back and reused
// without the old contents leaking; the single-token step and the batch step share slot 0; and the longest context still runs.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M13 · The batched step on the GPU")
struct MetalBatchTests {
    /// The tiny models of the CPU batch tests: dense, quantized, MQA with a tied head, partial rotary, and a mixture of experts.
    static let specs = BatchBackendTests.specs
    /// Every tiny model that the GPU can run in the single-token tests, for the checks where the kind of model matters.
    static let allSpecs = specs + MetalModelTests.moeCases

    /// Kernels dispatched by one batched step of a model whose layers are all of one kind: the embedding, the dispatches of each
    /// block, and (when some token wants logits) the gather, the final norm and the output matrix.
    static func dispatches(_ spec: TinyModelSpec, wantingLogits: Bool) -> Int {
        let attention = 10 + (spec.hasQKNorm ? 2 : 0)                   // norm, q k v, two RoPEs, append, attention, output, residual
        let feedForward = spec.experts > 0 ? 9 : 6                      // dense: norm, gate, up, SwiGLU, down, residual; MoE: see below
        // MoE: norm, router matrix, top-k, gate, up, SwiGLU, down, combine, residual: one dispatch for each, whatever the batch or `used`.
        return 1 + spec.blocks * (attention + feedForward) + (wantingLogits ? 3 : 0)
    }

    // MARK: Against the single-token step

    @Test("every row of every batch equals the single-token step's logits bit for bit, whatever else is in the batch",
          arguments: MetalBatchTests.allSpecs)
    func batchEqualsSolo(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: true) }
        let model = try MetalModel(weights: weights, capacity: 16, slots: 3)
        let compared = try BatchTesting.run(script, on: model, solo: solo)
        #expect(compared == 26, "every token of the script asked for logits and was compared")
        for (slot, tokens) in script.sequences.enumerated() { #expect(try model.cachedLength(slot: slot) == tokens.count) }
    }

    @Test("a token that does not ask for logits adds no row, and the tokens that do get exactly the rows they would have",
          arguments: MetalBatchTests.specs)
    func onlyWantedRowsComeBack(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        var script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)
        script.onlyLastOfRun = true
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: true) }
        let model = try MetalModel(weights: weights, capacity: 16, slots: 3)
        let compared = try BatchTesting.run(script, on: model, solo: solo)
        #expect(compared == script.plan.reduce(0) { $0 + $1.count }, "one row per run of one slot in one batch")
        // The cache is the same either way: the tokens that skipped the head still filled it.
        for (slot, tokens) in script.sequences.enumerated() { #expect(try model.cachedLength(slot: slot) == tokens.count) }
    }

    @Test("a wide batch, several tiles of the GEMV and many pairs of experts, equals the single-token steps too",
          arguments: [BatchBackendTests.specs[1], BatchBackendTests.specs[4]])
    func wideBatches(_ spec: TinyModelSpec) throws {
        let slots = 20
        let weights = try TinyModel(spec).weights()
        let lengths = [Int](repeating: 6, count: slots)
        // 40 items (five tiles of eight), then a decode step of all 20, then a chunk of three tokens each (60 items).
        let plan: [[(slot: Int, count: Int)]] = [(0..<slots).map { ($0, 2) }, (0..<slots).map { ($0, 1) }, (0..<slots).map { ($0, 3) }]
        let script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary, lengths: lengths, seed: 8), plan: plan)
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: true) }
        let model = try MetalModel(weights: weights, capacity: 8, slots: slots, maxBatch: 64)
        #expect(try BatchTesting.run(script, on: model, solo: solo) == slots * 6)
    }

    @Test("the GPU batch step agrees with the CPU batch model within 1e-4 and picks the same token", arguments: MetalBatchTests.specs)
    func agreesWithTheCPUBatchModel(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)
        let gpu = try MetalModel(weights: weights, capacity: 16, slots: 3)
        let cpu = try CPUBatchModel(weights: weights, capacity: 16, slots: 3)
        for (number, items) in script.batches().enumerated() {
            let actual = try gpu.stepBatch(items)
            let expected = try cpu.stepBatch(items)
            #expect(actual.count == expected.count)
            for (row, (a, e)) in zip(actual, expected).enumerated() {
                #expect(argmax(a) == argmax(e), "batch \(number), row \(row)")
                #expect(a.maxDifference(from: e) < 1e-4, "batch \(number), row \(row): \(a.maxDifference(from: e))")
            }
        }
    }

    // MARK: Prefill and decode

    @Test("a prompt prefilled in chunks of any size, then decoded one token at a time, gives the single-token step's logits throughout",
          arguments: [1, 2, 3, 5, 8, 16], [BatchBackendTests.specs[0], BatchBackendTests.specs[4]])
    func chunkedPrefillThenDecode(_ chunk: Int, _ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let prompt = BatchTesting.sequences(vocabulary: spec.vocabulary, lengths: [23], seed: 9)[0]
        let decodeSteps = 5

        let alone = try MetalModel(weights: weights, capacity: 32)
        var promptLogits: [[Float]] = []
        for (position, token) in prompt.enumerated() { promptLogits.append(try alone.step(token: token, position: position)) }
        var next = argmax(promptLogits[prompt.count - 1])
        var decoded: [(token: Int, logits: [Float])] = []
        for step in 0..<decodeSteps {
            let logits = try alone.step(token: next, position: prompt.count + step)
            decoded.append((next, logits))
            next = argmax(logits)
        }

        // Slot 1, so that slot 0 stays empty and the addressing of a later slot is part of the check.
        let model = try MetalModel(weights: weights, capacity: 32, slots: 2, maxBatch: 16)
        var start = 0
        while start < prompt.count {
            let end = min(start + chunk, prompt.count)
            let items = (start..<end).map { BatchItem(slot: 1, token: prompt[$0], position: $0, wantsLogits: $0 == end - 1) }
            #expect(try model.stepBatch(items) == [promptLogits[end - 1]], "the chunk that ends at position \(end - 1)")
            start = end
        }
        for (step, expected) in decoded.enumerated() {
            #expect(try model.stepBatch([BatchItem(slot: 1, token: expected.token, position: prompt.count + step)]) == [expected.logits],
                    "decode step \(step)")
        }
        #expect(try model.cachedLength(slot: 1) == prompt.count + decodeSteps && model.cachedLength(slot: 0) == 0)
    }

    @Test("the single-token step and the batch step share slot 0: a sequence can move between them at any position",
          arguments: [BatchBackendTests.specs[0], BatchBackendTests.specs[4]])
    func singleAndBatchShareSlotZero(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let tokens = BatchTesting.sequences(vocabulary: spec.vocabulary, lengths: [12], seed: 10)[0]
        let solo = try BatchTesting.soloLogits(weights: weights, tokens: tokens, gpu: true)
        let model = try MetalModel(weights: weights, capacity: 16, slots: 2)
        // 0..<5 as a chunk, 5..<8 one by one, 8..<10 as a batch of one each, 10 by `step`, 11 as a batch.
        let chunk = try model.stepBatch((0..<5).map { BatchItem(slot: 0, token: tokens[$0], position: $0, wantsLogits: $0 == 4) })
        #expect(chunk == [solo[4]])
        for position in 5..<8 { #expect(try model.step(token: tokens[position], position: position) == solo[position]) }
        for position in 8..<10 {
            #expect(try model.stepBatch([BatchItem(slot: 0, token: tokens[position], position: position)]) == [solo[position]])
        }
        #expect(try model.step(token: tokens[10], position: 10) == solo[10])
        #expect(try model.stepBatch([BatchItem(slot: 0, token: tokens[11], position: 11)]) == [solo[11]])
        #expect(try model.cachedLength == 12 && model.cachedLength(slot: 0) == 12 && model.cachedLength(slot: 1) == 0)
    }

    // MARK: Slots

    @Test("a slot that is cut back and reused does not leak its old contents, and the other slots do not notice", arguments: MetalBatchTests.specs)
    func slotReuse(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let sequences = BatchTesting.sequences(vocabulary: spec.vocabulary, lengths: [10, 8, 6], seed: 12)
        let solo = try sequences.map { try BatchTesting.soloLogits(weights: weights, tokens: $0, gpu: true) }
        let model = try MetalModel(weights: weights, capacity: 16, slots: 2)

        func feed(_ slot: Int, _ tokens: [Int], from start: Int = 0) throws -> [[Float]] {
            try model.stepBatch(tokens.enumerated().map { BatchItem(slot: slot, token: $1, position: start + $0) })
        }
        #expect(try feed(0, sequences[0]) == solo[0])
        #expect(try feed(1, sequences[1]) == solo[1])

        // Cut slot 0 back to 4 positions and run the same tokens again from there: the logits are the ones of the first run.
        try model.truncateCache(slot: 0, to: 4)
        #expect(try feed(0, Array(sequences[0][4...]), from: 4) == Array(solo[0][4...]), "re-running after a cut gives the same logits")
        // Empty it and reuse it for another sequence: nothing of the first one may be read.
        try model.truncateCache(slot: 0, to: 0)
        #expect(try feed(0, sequences[2]) == solo[2], "a reused slot behaves as a fresh one")
        // Slot 1 never moved: its next token gives what the solo continuation gives.
        let continued = try model.stepBatch([BatchItem(slot: 1, token: 7, position: sequences[1].count)])
        let alone = try MetalModel(weights: weights, capacity: 16)
        var last: [Float] = []
        for (position, token) in (sequences[1] + [7]).enumerated() { last = try alone.step(token: token, position: position) }
        #expect(continued == [last])
        #expect(try model.cachedLength(slot: 0) == sequences[2].count && model.cachedLength(slot: 1) == sequences[1].count + 1)
    }

    @Test("--trace-moe sees every token's routes: the batch's decisions are the single-token steps', for the slot and position they belong to")
    func traceMatchesSolo() throws {
        let spec = BatchBackendTests.specs[4]
        let weights = try TinyModel(spec).weights()
        let script = BatchScript(sequences: BatchTesting.sequences(vocabulary: spec.vocabulary), plan: BatchTesting.mixedPlan)

        // What each sequence's single-token run decides at each (position, layer).
        var expected: [[Int: [Int: MoERoute]]] = []
        for tokens in script.sequences {
            let alone = try MetalModel(weights: weights, capacity: 16)
            var routes: [Int: [Int: MoERoute]] = [:]
            alone.onMoE = { routes[$0.position, default: [:]][$0.layer] = $0 }
            for (position, token) in tokens.enumerated() { _ = try alone.step(token: token, position: position) }
            expected.append(routes)
        }

        let model = try MetalModel(weights: weights, capacity: 16, slots: 3)
        var seen = 0
        for items in script.batches() {
            var routes: [MoERoute] = []
            model.onMoE = { routes.append($0) }
            _ = try model.stepBatch(items)
            #expect(routes.count == items.count * spec.blocks, "every item, every layer")
            // Items in batch order, layers in order within an item.
            for (row, item) in items.enumerated() {
                for layer in 0..<spec.blocks {
                    let route = routes[row * spec.blocks + layer]
                    let reference = try #require(expected[item.slot][item.position]?[layer])
                    #expect(route.layer == layer && route.position == item.position)
                    #expect(route.expertIDs == reference.expertIDs && route.weights == reference.weights,
                            "slot \(item.slot), position \(item.position), layer \(layer)")
                    seen += 1
                }
            }
        }
        #expect(seen == script.sequences.reduce(0) { $0 + $1.count } * spec.blocks)
    }

    // MARK: One command buffer, a fixed number of dispatches

    @Test("a batch step is one command buffer and costs the same number of dispatches at every batch size, and fewer when no row wants logits",
          arguments: MetalBatchTests.allSpecs)
    func commandBuffersAndDispatches(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let model = try MetalModel(weights: weights, capacity: 60, slots: 1, maxBatch: 24)
        #expect(model.context.commandBuffersCommitted == 0, "building a model runs no GPU work")
        var length = 0
        var steps = 0
        // Under a tile of the GEMV, exactly one, one and one more, two, and the widest the model takes; 60 positions in all.
        for size in [1, 2, 8, 9, 16, 24] {
            let items = (0..<size).map { BatchItem(slot: 0, token: ($0 * 7 + length) % spec.vocabulary, position: length + $0) }
            _ = try model.stepBatch(items)
            length += size
            steps += 1
            #expect(model.context.commandBuffersCommitted == steps, "batch of \(size): one command buffer")
            #expect(model.lastDispatchCount == Self.dispatches(spec, wantingLogits: true), "batch of \(size): the count must not depend on it")
        }
        #expect(length == 60 && steps == 6)
        // No row wants logits: no gather, no final norm, no output matrix, and no rows back, but the cache still grows.
        let quiet = try MetalModel(weights: weights, capacity: 8, slots: 1, maxBatch: 8)
        let rows = try quiet.stepBatch((0..<6).map { BatchItem(slot: 0, token: $0, position: $0, wantsLogits: false) })
        #expect(rows.isEmpty && quiet.context.commandBuffersCommitted == 1)
        #expect(quiet.lastDispatchCount == Self.dispatches(spec, wantingLogits: false))
        #expect(try quiet.cachedLength(slot: 0) == 6)
    }

    // MARK: Refusals

    @Test("a refused batch is typed, does no GPU work, moves no slot, and the model carries on afterwards")
    func refusalsAreTypedAndHarmless() throws {
        let spec = TinyModelSpec()
        let weights = try TinyModel(spec).weights()
        let model = try MetalModel(weights: weights, capacity: 4, slots: 2, maxBatch: 5)
        _ = try model.stepBatch([BatchItem(slot: 0, token: 1, position: 0), BatchItem(slot: 1, token: 2, position: 0)])
        let committed = model.context.commandBuffersCommitted

        func refuses(_ items: [BatchItem], _ expected: BatchError, _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
            #expect(throws: expected, "\(what)", sourceLocation: sourceLocation) { try model.stepBatch(items) }
            #expect((try? model.cachedLength(slot: 0)) == 1 && (try? model.cachedLength(slot: 1)) == 1,
                    "\(what): a refused batch moved a slot", sourceLocation: sourceLocation)
            #expect(model.context.commandBuffersCommitted == committed, "\(what): a refused batch did GPU work", sourceLocation: sourceLocation)
        }
        refuses([], .emptyBatch, "an empty batch")
        refuses((0..<6).map { BatchItem(slot: 0, token: 1, position: 1 + $0) }, .tooManyItems(count: 6, maximum: 5), "more than the maximum")
        refuses([BatchItem(slot: 2, token: 1, position: 0)], .slotOutOfRange(slot: 2, slotCount: 2), "a slot that does not exist")
        refuses([BatchItem(slot: -1, token: 1, position: 0)], .slotOutOfRange(slot: -1, slotCount: 2), "a negative slot")
        refuses([BatchItem(slot: 0, token: 1, position: 2)], .positionNotSequential(slot: 0, expected: 1, got: 2), "a gap")
        refuses([BatchItem(slot: 0, token: 1, position: 0)], .positionNotSequential(slot: 0, expected: 1, got: 0), "a position already cached")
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
        #expect(try model.context.commandBuffersCommitted == committed && model.cachedLength(slot: 0) == 1)
        #expect(throws: KVCacheError.slotOutOfRange(5, slotCount: 2)) { try model.cachedLength(slot: 5) }
        #expect(throws: KVCacheError.slotOutOfRange(-1, slotCount: 2)) { try model.truncateCache(slot: -1, to: 0) }
        #expect(throws: KVCacheError.invalidTruncation(requested: 2, length: 1)) { try model.truncateCache(slot: 0, to: 2) }

        // After all that the model still gives the right logits.
        let rows = try model.stepBatch([BatchItem(slot: 0, token: 3, position: 1), BatchItem(slot: 1, token: 4, position: 1)])
        let alone = try MetalModel(weights: weights, capacity: 4)
        _ = try alone.step(token: 1, position: 0)
        #expect(rows[0] == (try alone.step(token: 3, position: 1)))
    }

    @Test("a model is built with at least one slot and a batch of at least one token; a batch can be exactly as wide as the model allows")
    func constructionAndTheWidestBatch() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()
        #expect(throws: KVCacheError.invalidLayout("the slot count is 0, but it must be at least 1")) {
            try MetalModel(weights: weights, capacity: 8, slots: 0)
        }
        let refused = #expect(throws: MetalError.self) { try MetalModel(weights: weights, capacity: 8, maxBatch: 0) }
        #expect(refused?.description == "invalid argument: the batch size is 0, but it must be at least 1")
        let model = try MetalModel(weights: weights, capacity: 8, slots: 2, maxBatch: 3)
        #expect(model.slotCount == 2 && model.maxBatchSize == 3 && model.capacity == 8 && model.kvLayout.slotCount == 2)
        #expect(try model.stepBatch((0..<3).map { BatchItem(slot: 1, token: $0, position: $0) }).count == 3)
        #expect(throws: BatchError.tooManyItems(count: 4, maximum: 3)) {
            try model.stepBatch((3..<7).map { BatchItem(slot: 1, token: $0, position: $0) })
        }
    }

    // MARK: The longest context

    @Test("a slot filled to the attention kernel's limit of 4,096 positions, in chunks, gives the single-token step's logits at every chunk end")
    func longestContext() throws {
        let spec = TinyModelSpec(vocabulary: 64, seed: 21)
        let weights = try TinyModel(spec).weights()
        let length = StepEncoder.maximumContext
        let tokens = BatchTesting.sequences(vocabulary: spec.vocabulary, lengths: [length], seed: 22)
        let solo = try BatchTesting.soloLogits(weights: weights, tokens: tokens[0], gpu: true)
        // 64 chunks of 64 tokens; only the last token of a chunk wants logits.
        let script = BatchScript(sequences: tokens, plan: [[(slot: Int, count: Int)]](repeating: [(0, 64)], count: length / 64), onlyLastOfRun: true)
        let model = try MetalModel(weights: weights, capacity: length, slots: 1, maxBatch: 64)
        #expect(try BatchTesting.run(script, on: model, solo: [solo]) == length / 64)
        #expect(try model.cachedLength(slot: 0) == length)
        #expect(throws: BatchError.capacityExceeded(slot: 0, position: length, capacity: length)) {
            try model.stepBatch([BatchItem(slot: 0, token: 1, position: length)])
        }
    }
}
