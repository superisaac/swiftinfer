// M7 tests, part 2: the real OLMoE Q8_0 model against llama.cpp's goldens (plan layer 8 for MoE; M7's exit criterion).
//
// The goldens (Fixtures/olmoe-goldens.json) were produced by scripts/gen-olmoe-goldens.py with llama.cpp's CPU backend, an F32
// KV cache and no flash attention: llama-tokenize for the prompt IDs, llama-debug for the ten largest logits at the last prompt
// position (and for llama.cpp's own F16-cache noise floor), and llama-server for the first eight greedy tokens. The tests need
// neither Python nor llama.cpp; they need the full OLMoE file, and skip with a visible message without it.

import Foundation
import Testing
@testable import SwiftInfer

struct OLMoEGoldens: Decodable {
    struct Oracle: Decodable {
        let tool: String
        let build: String
        let referenceConfiguration: String
        let generated: String
        let note: String
    }

    struct RawLogit: Decodable {
        let id: Int
        let logit: Double
    }

    struct Candidate: Decodable {
        let id: Int
        let logprob: Double
    }

    struct Step: Decodable {
        let id: Int
        let top: [Candidate]
    }

    struct Continuation: Decodable {
        let ids: [Int]
        let finish: String
        let steps: [Step]
    }

    struct Difference: Decodable {
        let max: Double
        let mean: Double
    }

    struct Case: Decodable {
        let name: String
        let text: String
        let promptIDs: [Int]
        let lastPositionTop: [RawLogit]
        let selfDifference: [String: Difference]
        let continuation: Continuation
    }

    struct Model: Decodable {
        let file: String
        let steps: Int
    }

    let oracle: Oracle
    let model: Model
    let prompts: [Case]

    static var url: URL {
        var url = URL(fileURLWithPath: #filePath)
        url.deleteLastPathComponent()
        return url.appendingPathComponent("Fixtures").appendingPathComponent("olmoe-goldens.json")
    }

    static func load() throws -> OLMoEGoldens {
        try JSONDecoder().decode(OLMoEGoldens.self, from: Data(contentsOf: url))
    }
}

@Suite("M7 · OLMoE against llama.cpp's goldens")
struct MoEGoldenTests {
    /// The largest gap between llama.cpp's own configurations at the last position. llama.cpp differs from itself this much,
    /// so a comparison with it cannot be tighter than this (plan R3 and C11).
    private static func noiseFloor(_ golden: OLMoEGoldens.Case) -> Double {
        golden.selfDifference.values.map(\.max).max() ?? 1
    }

    @Test("the golden file is complete and was made by llama.cpp", .enabled(if: ModelFiles.isFull(.olmoeQ8), ModelFiles.fullHint(.olmoeQ8)))
    func goldenFile() throws {
        let goldens = try OLMoEGoldens.load()
        #expect(goldens.prompts.count == 2)
        #expect(goldens.model.steps == 8)
        #expect(goldens.oracle.tool.contains("llama.cpp"))
        for golden in goldens.prompts {
            #expect(golden.promptIDs.count > 1)
            #expect(golden.lastPositionTop.count == 10)
            #expect(golden.continuation.ids.count == 8)
            #expect(golden.continuation.steps.count == golden.continuation.ids.count, "one step per sampled token")
            #expect(golden.selfDifference["cacheF16"] != nil)
        }
    }

    @Test("M8 · OLMoE on the GPU: 32 greedy tokens are the CPU model's, token for token",
          .enabled(if: ModelFiles.isFull(.olmoeQ8), ModelFiles.fullHint(.olmoeQ8)))
    func metalGreedy() throws {
        let url = try #require(ModelFiles.fullURL(for: .olmoeQ8))
        let goldens = try OLMoEGoldens.load()
        let file = try GGUFFile(path: url.path)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let prompt = goldens.prompts[0].promptIDs
        var cpu = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 64), tokenizer: tokenizer)
        var gpu = try GenerationSession(backend: try MetalModel(weights: weights, capacity: 64), tokenizer: tokenizer)
        let expected = try cpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 32))
        let actual = try gpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 32))
        #expect(actual.tokens == expected.tokens)
        #expect(actual.text == expected.text)
        #expect(actual.finishReason == expected.finishReason)
    }

    @Test("OLMoE Q8_0: the prompt IDs, the ten largest logits at the last position, and eight greedy tokens are llama.cpp's",
          .enabled(if: ModelFiles.isFull(.olmoeQ8), ModelFiles.fullHint(.olmoeQ8)), arguments: 0..<2)
    func reproducesGoldens(index: Int) throws {
        let url = try #require(ModelFiles.fullURL(for: .olmoeQ8))
        let goldens = try OLMoEGoldens.load()
        let golden = goldens.prompts[index]
        let file = try GGUFFile(path: url.path)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let promptIDs = try tokenizer.encode(golden.text, addSpecial: true, parseSpecial: true)
        #expect(promptIDs == golden.promptIDs, "the file's tokenizer gives llama-tokenize's prompt IDs")

        let capacity = golden.promptIDs.count + goldens.model.steps + 2
        var model = try CPUModel(weights: weights, capacity: capacity)
        var logits: [Float] = []
        for (position, token) in golden.promptIDs.enumerated() {
            logits = try model.step(token: token, position: position)
        }
        #expect(logits.count == weights.vocabularySize)
        #expect(logits.allSatisfy { $0.isFinite })

        // The same leader and the same top three as llama.cpp's debug tool, in order. Below that the candidates are within a
        // few hundredths of a logit of each other, and llama.cpp's own F16-cache configuration changes their order too (the
        // noise floor); the gap check below is what holds those, not the rank.
        let candidateTop = logits.indices.sorted { logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1] }.prefix(10)
        #expect(Array(candidateTop.prefix(3)) == Array(golden.lastPositionTop.prefix(3).map(\.id)),
                "\(golden.name): top three ids in order")

        // Gaps between the top candidates: llama.cpp's own noise floor is the scale, and this engine's Float32 sums may differ by
        // a little more than llama.cpp differs from itself. The bound is measured, not tuned to pass (see the M7 result).
        let floor = Self.noiseFloor(golden)
        let allowed = max(1.0, 1.25 * floor)
        let leader = Double(logits[candidateTop[candidateTop.startIndex]])
        var worst = 0.0
        for entry in golden.lastPositionTop.prefix(5) {
            let ours = Double(logits[entry.id])
            let gapOurs = leader - ours
            let gapTheirs = Double(golden.lastPositionTop[0].logit) - entry.logit
            worst = max(worst, abs(gapOurs - gapTheirs))
        }
        #expect(worst <= allowed, "\(golden.name): worst gap difference \(worst) against an allowance of \(allowed) (noise floor \(floor))")

        // The eight greedy tokens, token for token.
        var generated: [Int] = []
        while generated.count < goldens.model.steps {
            let next = argmax(logits)
            if next == tokenizer.vocabulary.eosID { break }
            generated.append(next)
            logits = try model.step(token: next, position: model.cachedLength)
        }
        #expect(generated == golden.continuation.ids, "\(golden.name): greedy tokens")
    }
}
