// M4 tests, part 10: "cached equals full-recompute logits within 1e-4" (the M4 exit criterion), on the real SmolLM2 Q8_0.
//
// Two comparisons, because they answer two different questions.
//
//   independent reference   The reference of Support/TinyModel.swift runs the whole sequence at once, in Double, with a causal
//                           mask, no cache and RoPE written as one formula per feature. It borrows the library's row decoding
//                           and GEMV (a real model is too big to decode in a test, and those two have their own independent
//                           tests), so what it checks at the scale of a real model is the wiring: the order of the operations,
//                           the GQA mapping 9 query heads to 3 key/value heads, the RoPE angles of 64 features, the cache, and
//                           the tied head. Its configuration is typed in from plan section 4.2, not read back from the library.
//   fresh recompute         The same model, with an empty cache, fed the tokens up to a position, must give exactly the logits
//                           that the cached run gave at that position. The kernels are shared, so this is bit for bit: any
//                           difference at all would mean that the cache changed an answer.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · SmolLM2: cached logits against a full recompute")
struct RealModelRecomputeTests {
    /// "Once upon a time" and the first six tokens llama.cpp continues it with (", I was a young man,"): ten tokens.
    private static func tokens(_ run: SmolLM2Run.Loaded) throws -> [Int] {
        let golden = try #require(run.model.prompts.first { $0.name == "once-upon-a-time" })
        return golden.promptIDs + golden.continuation.ids.prefix(6)
    }

    private static func cachedLogits(_ run: SmolLM2Run.Loaded, tokens: [Int]) throws -> [[Float]] {
        var model = try CPUModel(weights: run.weights, capacity: tokens.count)
        return try tokens.enumerated().map { try model.step(token: $1, position: $0) }
    }

    @Test("cached logits equal an independent full-sequence recompute within 1e-4, at every position of a ten-token text",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func independentReference() throws {
        let run = try SmolLM2Run.require()
        let tokens = try Self.tokens(run)
        #expect(tokens.count == 10)

        // SmolLM2-135M, from plan section 4.2: 30 blocks, 576 wide, 9 query heads and 3 key/value heads of 64 features, RoPE over
        // all 64 with base 100000 and adjacent pairs (llama's NORM), epsilon 1e-5 as the float32 the file stores.
        let reference = ReferenceTransformer(
            blocks: 30, embedding: 576, heads: 9, kvHeads: 3, headDimension: 64, rotatedFeatures: 64,
            ropeBase: 100_000, epsilon: Double(Float(1e-5)), pairing: .adjacent, weights: FileWeights(file: run.weights.file))
        let expected = reference.logits(tokens: tokens)
        let actual = try Self.cachedLogits(run, tokens: tokens)

        #expect(actual.count == 10 && actual.allSatisfy { $0.count == 49_152 })
        for position in tokens.indices {
            let worst = CPUModelTests.worstDifference([actual[position]], [expected[position]])
            #expect(worst < 1e-4, "position \(position): the largest difference over 49,152 logits is \(worst)")
        }
        // The comparison is not vacuous: a wrong RoPE pairing in the reference moves the logits by far more.
        var wrong = reference
        wrong.pairing = .halves
        #expect(CPUModelTests.worstDifference([actual[9]], [wrong.logits(tokens: tokens)[9]]) > 0.1)
    }

    @Test("a fresh model fed the tokens up to a position gives exactly the logits that the cached run gave there",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func freshRecompute() throws {
        let run = try SmolLM2Run.require()
        let tokens = try Self.tokens(run)
        let cached = try Self.cachedLogits(run, tokens: tokens)
        for position in [0, 3, 6, 9] {
            let fresh = try Self.cachedLogits(run, tokens: Array(tokens.prefix(position + 1)))
            #expect(fresh.last == cached[position], "position \(position)")
        }
    }

    @Test("rolling the cache back and running the tail again gives the same logits as the first time, on the real model",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func rollbackOnTheRealModel() throws {
        let run = try SmolLM2Run.require()
        let tokens = try Self.tokens(run)
        var model = try CPUModel(weights: run.weights, capacity: tokens.count)
        let first = try tokens.enumerated().map { try model.step(token: $1, position: $0) }
        try model.truncateCache(to: 5)
        let again = try tokens.enumerated().dropFirst(5).map { try model.step(token: $1, position: $0) }
        #expect(again == Array(first.dropFirst(5)))
    }

    @Test("the cache budget of SmolLM2 is the 45 KiB per position of the plan, and the allocation equals the formula",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func budget() throws {
        let run = try SmolLM2Run.require()
        let model = try CPUModel(weights: run.weights, capacity: 4096)
        // 2 · layers · positions · KV heads · head dimension · 4 bytes = 2 · 30 · 4096 · 3 · 64 · 4.
        #expect(model.cache.layout.budgetBytes == 2 * 30 * 4096 * 3 * 64 * 4)
        #expect(model.cache.layout.bytesPerPosition == 46_080, "45 KiB per position")
        #expect(model.cache.allocatedBytes == model.cache.layout.budgetBytes)
    }
}
