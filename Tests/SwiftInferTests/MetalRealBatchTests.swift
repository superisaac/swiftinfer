// M13 tests, part 4: the pinned models in a batch on the GPU (plan 7.12, decision D18; course P045).
//
// MetalBatchTests shows the property on tiny models of every shape, and MetalBatchKernelTests shows it kernel by kernel. This file
// shows it on the real files, with real weights, real depth and real text: SmolLM2 Q8_0 (30 blocks, a tied head), and OLMoE in Q8_0
// and in Q4_0 (16 blocks, 64 experts of which 8 are used per token, a separate head, Q6_K in the Q4_0 file). Three things are
// checked on each:
//
//   - every row of a batch is the single-token step's logits for that sequence, bit for bit, whatever else is in the batch: in batches
//     of mixed shapes, and in batches as wide as twenty, which uses every tile of the batched GEMV (1, 2, 4 and 8 vectors, ragged);
//   - a prompt prefilled in chunks and then decoded gives the single-token step's logits at every position it asked for;
//   - a scheduler serving several prompts at once, with fewer slots than prompts, gives each the tokens, the text and the end that
//     the session gives it alone.
//
// Each suite is skipped, with a message that says how to get the file, when the file is absent. They are serialized: two OLMoE files
// are 11 GB between them.

import Foundation
import Testing
@testable import SwiftInfer

/// A pinned model, its tokenizer and some real text, loaded once for every test that asks for it.
private final class RealBatchModel: Sendable {
    let weights: ModelWeights
    let tokenizer: Tokenizer
    /// The tokens of the passage below, with no special tokens: prompts and sequences are cut from them.
    let text: [Int]

    private static let passage = """
        Once upon a time there was a small robot who wanted to learn how the sea works. Every morning it walked down to the harbour and \
        watched the boats leave. The capital of France is Paris, and the capital of Italy is Rome. A mixture of experts routes each \
        token to a few of many feed-forward networks, so most of the weights stay unused for any one token. In Swift, a function that \
        can fail is marked with the throws keyword, and its caller must say try. The tide comes in twice a day, and the moon pulls it. \
        To make a good soup, start with a heavy pot, cook the onions slowly, and add the salt late. Light travels about three hundred \
        thousand kilometres in a second, which is why the stars we see are always a little out of date.
        """

    private init(_ url: URL) throws {
        let file = try GGUFFile(path: url.path)
        weights = try ModelWeights(file: file)
        tokenizer = try Tokenizer(file: file)
        text = try tokenizer.encode(Self.passage, addSpecial: false)
    }

    private static let smol = loaded(.smolLM2Q8)
    private static let olmoeQ8 = loaded(.olmoeQ8)
    private static let olmoeQ4 = loaded(.olmoeQ4)

    private static func loaded(_ model: PinnedModel) -> Result<RealBatchModel, any Error>? {
        guard let url = ModelFiles.fullURL(for: model) else { return nil }
        return Result { try RealBatchModel(url) }
    }

    static func require(_ model: PinnedModel) throws -> RealBatchModel {
        let result: Result<RealBatchModel, any Error>?
        switch model {
        case .smolLM2Q8: result = smol
        case .olmoeQ8: result = olmoeQ8
        case .olmoeQ4: result = olmoeQ4
        }
        return try #require(result, ModelFiles.fullHint(model)).get()
    }

    /// `length` tokens of the text from `start`, wrapping around at the end.
    func slice(from start: Int, length: Int) -> [Int] {
        (0..<length).map { text[(start + $0) % text.count] }
    }
}

/// The checks, once for each model; the suites below only say which file they are for.
private enum RealBatchChecks {
    /// Three sequences of 9, 6 and 11 tokens in the mixed plan of the tiny-model tests: a prefill chunk alone, two chunks of two
    /// slots, decode steps of all three in both orders, chunks of two, and a ragged tail.
    static func rowsEqualSolo(_ model: PinnedModel) throws {
        let real = try RealBatchModel.require(model)
        let lengths = [9, 6, 11]
        let script = BatchScript(sequences: lengths.enumerated().map { real.slice(from: 17 * $0.offset, length: $0.element) },
                                 plan: BatchTesting.mixedPlan)
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: real.weights, tokens: $0, gpu: true) }
        let backend = try MetalModel(weights: real.weights, capacity: 16, slots: 3)
        let compared = try BatchTesting.run(script, on: backend, solo: solo)
        #expect(compared == lengths.reduce(0, +), "every token of the script asked for logits and was compared")
    }

    /// Twenty sequences that leave one round at a time: the batches have 20, 17, 9, 8, 5, 4, 3, 2 and 1 tokens, so the GEMV runs
    /// with a tile of 8 (ragged at 20, 17, 9 and 5), of 4 (full at 4, ragged at 3), of 2 and of 1, and in up to three tiles.
    static func wideBatches(_ model: PinnedModel) throws {
        let real = try RealBatchModel.require(model)
        let widths = [20, 17, 9, 8, 5, 4, 3, 2, 1]
        let lengths = (0..<widths[0]).map { slot in widths.filter { $0 > slot }.count }
        let script = BatchScript(sequences: lengths.enumerated().map { real.slice(from: 5 * $0.offset, length: $0.element) },
                                 plan: widths.map { width in (0..<width).map { (slot: $0, count: 1) } })
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: real.weights, tokens: $0, gpu: true) }
        let backend = try MetalModel(weights: real.weights, capacity: 16, slots: widths[0], maxBatch: widths[0])
        let compared = try BatchTesting.run(script, on: backend, solo: solo)
        #expect(compared == lengths.reduce(0, +))
        #expect(script.plan.map(\.count) == widths, "one batch per width")
    }

    /// A prompt of 44 tokens in chunks of 7 beside a second one of 12 in chunks of 2, then two single decode steps: only the last
    /// token of each run asks for logits, which is a prefill chunk's rule, and each must be the single-token step's.
    static func chunkedPrefillThenDecode(_ model: PinnedModel) throws {
        let real = try RealBatchModel.require(model)
        var plan: [[(slot: Int, count: Int)]] = Array(repeating: [(slot: 0, count: 7), (slot: 1, count: 2)], count: 6)
        plan += [[(slot: 0, count: 1)], [(slot: 0, count: 1)]]
        var script = BatchScript(sequences: [real.slice(from: 3, length: 44), real.slice(from: 61, length: 12)], plan: plan)
        script.onlyLastOfRun = true
        let solo = try script.sequences.map { try BatchTesting.soloLogits(weights: real.weights, tokens: $0, gpu: true) }
        let backend = try MetalModel(weights: real.weights, capacity: 48, slots: 2)
        let compared = try BatchTesting.run(script, on: backend, solo: solo)
        #expect(compared == 6 * 2 + 2, "the last token of each run: two slots in six batches, then one in two")
    }

    /// Four prompts of different lengths and three slots: the fourth waits for a slot, the others are prefilled in chunks of four
    /// while the first to finish is already decoding. Each must end as it ends alone.
    static func schedulerEqualsSolo(_ model: PinnedModel, newTokens: Int) throws {
        let real = try RealBatchModel.require(model)
        let prompts = [5, 14, 3, 9].enumerated().map { real.slice(from: 23 * $0.offset + 1, length: $0.element) }
        let capacity = 40
        let backend = try MetalModel(weights: real.weights, capacity: capacity, slots: 3, maxBatch: 16)
        let scheduler = try BatchScheduler(backend: backend, tokenizer: real.tokenizer,
                                           configuration: SchedulerConfiguration(maxBatchTokens: 16, prefillChunk: 4))
        let requests = prompts.map { GenerationRequest(promptTokens: $0, maxNewTokens: newTokens) }
        let ids = try requests.map { try scheduler.submit($0) }
        var done: [RequestID: Result<GenerationResult, any Error>] = [:]
        var steps = 0
        while scheduler.hasWork {
            for completion in scheduler.step() { done[completion.id] = completion.outcome }
            steps += 1
            try #require(steps < 1000, "the scheduler does not finish")
        }
        for (index, request) in requests.enumerated() {
            let solo = try MetalModel(weights: real.weights, capacity: capacity)
            var session = try GenerationSession(backend: solo, tokenizer: real.tokenizer)
            let expected = try session.generate(request)
            let actual = try #require(done[ids[index]], "prompt \(index) has no result").get()
            BatchSchedulerTests.expectSame(actual, expected, "prompt \(index) of \(prompts[index].count) tokens")
            #expect(actual.tokens.count > 0, "prompt \(index) generated nothing")
        }
    }
}

@Suite("M13 · SmolLM2 Q8_0 in a batch on the GPU", .serialized, .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
struct MetalRealBatchSmolLM2Tests {
    @Test("every row of a batch of mixed shapes is the single-token step's logits, bit for bit")
    func rowsEqualSolo() throws { try RealBatchChecks.rowsEqualSolo(.smolLM2Q8) }

    @Test("batches of 20, 17, 9, 8, 5, 4, 3, 2 and 1 tokens use every tile of the GEMV and equal the single-token steps, bit for bit")
    func wideBatches() throws { try RealBatchChecks.wideBatches(.smolLM2Q8) }

    @Test("a prompt prefilled in chunks and then decoded gives the single-token step's logits at every position that asked for them")
    func chunkedPrefillThenDecode() throws { try RealBatchChecks.chunkedPrefillThenDecode(.smolLM2Q8) }

    @Test("four prompts served by three slots end as the session ends each of them alone")
    func schedulerEqualsSolo() throws { try RealBatchChecks.schedulerEqualsSolo(.smolLM2Q8, newTokens: 24) }
}

@Suite("M13 · OLMoE Q8_0 in a batch on the GPU", .serialized, .enabled(if: ModelFiles.isFull(.olmoeQ8), ModelFiles.fullHint(.olmoeQ8)))
struct MetalRealBatchOLMoEQ8Tests {
    @Test("every row of a batch of mixed shapes is the single-token step's logits, bit for bit, experts included")
    func rowsEqualSolo() throws { try RealBatchChecks.rowsEqualSolo(.olmoeQ8) }

    @Test("batches of 20, 17, 9, 8, 5, 4, 3, 2 and 1 tokens use every tile of the GEMV and equal the single-token steps, bit for bit")
    func wideBatches() throws { try RealBatchChecks.wideBatches(.olmoeQ8) }

    @Test("a prompt prefilled in chunks and then decoded gives the single-token step's logits at every position that asked for them")
    func chunkedPrefillThenDecode() throws { try RealBatchChecks.chunkedPrefillThenDecode(.olmoeQ8) }

    @Test("four prompts served by three slots end as the session ends each of them alone")
    func schedulerEqualsSolo() throws { try RealBatchChecks.schedulerEqualsSolo(.olmoeQ8, newTokens: 12) }
}

@Suite("M13 · OLMoE Q4_0 in a batch on the GPU", .serialized, .enabled(if: ModelFiles.isFull(.olmoeQ4), ModelFiles.fullHint(.olmoeQ4)))
struct MetalRealBatchOLMoEQ4Tests {
    @Test("every row of a batch of mixed shapes is the single-token step's logits, bit for bit, with the Q6_K head")
    func rowsEqualSolo() throws { try RealBatchChecks.rowsEqualSolo(.olmoeQ4) }

    @Test("batches of 20, 17, 9, 8, 5, 4, 3, 2 and 1 tokens use every tile of the GEMV and equal the single-token steps, bit for bit")
    func wideBatches() throws { try RealBatchChecks.wideBatches(.olmoeQ4) }

    @Test("four prompts served by three slots end as the session ends each of them alone")
    func schedulerEqualsSolo() throws { try RealBatchChecks.schedulerEqualsSolo(.olmoeQ4, newTokens: 12) }
}
