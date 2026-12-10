// M4 tests, part 9: SmolLM2 Q8_0 against llama.cpp's own greedy generations (verification layer 8, plan sections 4.1b and 8).
//
// Fixtures/generation-goldens.json was produced by scripts/gen-generation-goldens.py: llama.cpp (build 12977) ran four prompts
// on the CPU backend with an F32 KV cache and no flash attention, and the script kept the IDs of the prompt, the greedy
// continuation with the five likeliest tokens at every step, and the largest raw logits at the last prompt position.
//
// What "match" can mean. llama.cpp is not bit-reproducible against itself: its F16 cache and its Metal backend give logits that
// differ from the reference configuration by up to 1.07 (mean 0.14 to 0.37) at the last prompt position, and its CPU path
// rounds the activations to Q8_0 before every dot product, which this engine does not (plan C11, risk R3). So the comparison is
// by rank and by gap, and every tolerance below is set against that measured noise floor, not tuned to the output:
//
//   top-1       at every step our most likely token is llama.cpp's, unless the two are a near tie for both of us (a gap under
//               `tieMargin` in log-probability) -- the plan's "or the first divergence is explained by a near tie"
//   gaps        the distance from the leader to each of the other four candidates agrees with llama.cpp's to within the noise
//               floor (`gapTolerance`), and on average to within `meanGapTolerance`
//   raw logits  the ten largest logits at the last prompt position agree within `noiseSlack` times the largest difference that
//               llama.cpp's other configurations show on the same prompt (stored in the file as `selfDifference`)
//
// Measured when these tests were written (2026-12-10) with an unoptimized build of the library; the optimized build that the
// package uses in debug configuration afterwards passes the same tolerances:
//   gap deviation   worst 0.31 / 0.34 / 0.58 / 0.33 over the four prompts, mean 0.10 / 0.10 / 0.15 / 0.13
//   raw top-10      worst 0.95 / 0.27 / 0.29 against noise floors of 1.07 / 0.92 / 0.76 (the maximum of F16 cache and Metal)
//   top-1           agrees at every one of the 104 steps with teacher forcing, except the last step of the chat prompt, where
//                   llama.cpp prefers the end-of-sequence token by 0.081 and this engine prefers token 657 by 0.057
//
// A broken model fails these tests by a wide margin: a transposed matrix, the wrong RoPE pairing, a wrong GQA mapping or a lost
// tied head gives gaps off by several units and a different top-1 almost everywhere, not a difference of a few tenths.

import Foundation
import Testing
@testable import SwiftInfer

/// One prompt of the golden file, run through this engine with teacher forcing: the prompt, then the tokens llama.cpp chose.
struct GoldenComparison {
    struct Disagreement {
        /// Which sampled token (0 is the first one generated).
        let step: Int
        let ours: Int
        let golden: Int
        /// How far below its own choice llama.cpp puts our token, in log-probability. nil if our token is not in its top five.
        let goldenGap: Double?
        /// How far below our own choice we put llama.cpp's token, in logits.
        let ourGap: Double
    }

    let prompt: GenerationGoldens.Prompt
    /// Our logits after the last prompt token: the distribution of the first generated token.
    let firstLogits: [Float]
    let disagreements: [Disagreement]
    /// For every candidate of every step except the leader: |our gap to the leader - llama.cpp's gap to the leader|.
    let gapDeviations: [Double]

    var worstGapDeviation: Double { gapDeviations.max() ?? 0 }
    var meanGapDeviation: Double { gapDeviations.isEmpty ? 0 : gapDeviations.reduce(0, +) / Double(gapDeviations.count) }
}

/// SmolLM2, the goldens and the comparison, computed once for every test of this file (about 160 steps).
enum SmolLM2Run {
    struct Loaded {
        let weights: ModelWeights
        let tokenizer: Tokenizer
        let model: GenerationGoldens.Model
        let comparisons: [GoldenComparison]
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
    }

    /// nil when the complete model file is absent; a `Result` so that a failure to load is reported and not mistaken for absence.
    static let loaded: Result<Loaded, any Error>? = {
        guard let url = ModelFiles.fullURL(for: .smolLM2Q8) else { return nil }
        return Result { try load(url) }
    }()

    static func require() throws -> Loaded {
        try #require(loaded, ModelFiles.fullHint(.smolLM2Q8)).get()
    }

    private static func load(_ url: URL) throws -> Loaded {
        guard let model = try GenerationGoldens.load().models["smollm2"] else { throw Failure(description: "the golden file has no smollm2 entry") }
        let file = try GGUFFile(path: url.path)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        return Loaded(
            weights: weights, tokenizer: tokenizer, model: model,
            comparisons: try model.prompts.map { try compare($0, weights: weights) })
    }

    private static func compare(_ prompt: GenerationGoldens.Prompt, weights: ModelWeights) throws -> GoldenComparison {
        let steps = prompt.continuation.steps
        // The tokens that are fed: the prompt, then every token llama.cpp chose except the last one it sampled.
        let fed = prompt.promptIDs + steps.dropLast().map(\.id)
        var model = try CPUModel(weights: weights, capacity: fed.count)
        var firstLogits: [Float] = []
        var disagreements: [GoldenComparison.Disagreement] = []
        var deviations: [Double] = []
        for (position, token) in fed.enumerated() {
            let logits = try model.step(token: token, position: position)
            let index = position - (prompt.promptIDs.count - 1)
            guard index >= 0 else { continue }                                  // still inside the prompt
            if index == 0 { firstLogits = logits }
            let step = steps[index]
            let leader = step.top[0]
            let ours = argmax(logits)
            if ours != step.id {
                disagreements.append(GoldenComparison.Disagreement(
                    step: index, ours: ours, golden: step.id,
                    goldenGap: step.top.first { $0.id == ours }.map { leader.logprob - $0.logprob },
                    ourGap: Double(logits[ours]) - Double(logits[step.id])))
            }
            for candidate in step.top.dropFirst() {
                let goldenGap = candidate.logprob - leader.logprob
                let ourGap = Double(logits[candidate.id]) - Double(logits[leader.id])
                deviations.append(abs(goldenGap - ourGap))
            }
        }
        return GoldenComparison(prompt: prompt, firstLogits: firstLogits, disagreements: disagreements, gapDeviations: deviations)
    }
}

@Suite("M4 · SmolLM2 against llama.cpp's greedy generations")
struct GenerationGoldenTests {
    /// Two tokens closer than this, in log-probability, are a near tie: either may win.
    static let tieMargin = 0.5
    /// llama.cpp's own configurations differ by up to 1.07 in a logit, so no comparison with it can be tighter than about this.
    static let gapTolerance = 1.0
    /// More than twice the largest mean deviation measured (0.15): catches a drift that no single step shows.
    static let meanGapTolerance = 0.35
    /// The raw logits may differ by this multiple of llama.cpp's own largest difference between configurations.
    static let noiseSlack = 1.25

    private static func isNearTie(_ difference: GoldenComparison.Disagreement) -> Bool {
        (difference.goldenGap.map { $0 < tieMargin } ?? false) && difference.ourGap < tieMargin
    }

    // MARK: The fixture

    @Test("the golden file is intact: it names its oracle and its configuration, and every step lists five candidates, best first")
    func fixture() throws {
        let goldens = try GenerationGoldens.load()
        #expect(goldens.oracle.build.contains("1579b0254"), "the oracle must be named: \(goldens.oracle.build)")
        #expect(goldens.oracle.referenceConfiguration.contains("-ctk f32 -ctv f32 -fa off"))
        let model = try #require(goldens.models["smollm2"])
        #expect(model.file == "SmolLM2-135M-Instruct-Q8_0.gguf" && model.steps == 32)
        #expect(model.prompts.map(\.name) == ["once-upon-a-time", "capital-of-france", "python-function", "chat-turn"])
        for prompt in model.prompts {
            let continuation = prompt.continuation
            #expect(!prompt.promptIDs.isEmpty && !continuation.ids.isEmpty, "\(prompt.name)")
            #expect(continuation.ids == continuation.steps.prefix(continuation.ids.count).map(\.id), "\(prompt.name): ids are the steps' choices")
            for step in continuation.steps {
                #expect(step.top.count == 5 && step.id == step.top[0].id, "\(prompt.name): the choice is the leader")
                #expect(zip(step.top, step.top.dropFirst()).allSatisfy { $0.logprob >= $1.logprob }, "\(prompt.name): best first")
            }
            switch continuation.finish {
            case "eos":
                // The step that sampled the EOS has an entry but no generated token. 2 is SmolLM2's `<|im_end|>`.
                #expect(continuation.steps.count == continuation.ids.count + 1 && continuation.steps.last?.id == 2, "\(prompt.name)")
            case "length":
                #expect(continuation.ids.count == model.steps && continuation.steps.count == model.steps, "\(prompt.name)")
            default:
                Issue.record("\(prompt.name): unknown finish '\(continuation.finish)'")
            }
            #expect((prompt.lastPositionTop == nil) == (prompt.selfDifference == nil), "\(prompt.name): raw logits come with their noise floor")
            if let top = prompt.lastPositionTop {
                #expect(top.count == 10 && top[0].id == continuation.ids[0], "\(prompt.name)")
                #expect(zip(top, top.dropFirst()).allSatisfy { $0.logit >= $1.logit }, "\(prompt.name): best first")
            }
        }
    }

    // MARK: Against SmolLM2

    @Test("our tokenizer gives the IDs that llama.cpp fed its model for each prompt",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func promptTokenization() throws {
        let run = try SmolLM2Run.require()
        for prompt in run.model.prompts {
            #expect(try run.tokenizer.encode(prompt.text, addSpecial: true, parseSpecial: true) == prompt.promptIDs, "\(prompt.name)")
        }
    }

    @Test("teacher forced: at every step our top choice is llama.cpp's, or the two tokens are a near tie for both engines",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func teacherForced() throws {
        let run = try SmolLM2Run.require()
        var count = 0
        for comparison in run.comparisons {
            for difference in comparison.disagreements {
                count += 1
                #expect(Self.isNearTie(difference),
                        "\(comparison.prompt.name), step \(difference.step): we choose \(difference.ours), llama.cpp \(difference.golden); llama.cpp puts ours \(difference.goldenGap.map { String($0) } ?? "outside its top five") below its choice and we put its token \(difference.ourGap) below ours")
            }
        }
        // Near ties are allowed, but they must stay rare: one in 104 steps measured, the last step of the chat prompt.
        #expect(count <= 2, "\(count) steps disagree about the top token")
    }

    @Test("the other four candidates sit at the distances from the leader that llama.cpp puts them, within its own noise floor",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func candidateGaps() throws {
        let run = try SmolLM2Run.require()
        for comparison in run.comparisons {
            let name = comparison.prompt.name
            #expect(comparison.gapDeviations.count == 4 * comparison.prompt.continuation.steps.count, "\(name)")
            #expect(comparison.worstGapDeviation <= Self.gapTolerance, "\(name): worst deviation \(comparison.worstGapDeviation)")
            #expect(comparison.meanGapDeviation <= Self.meanGapTolerance, "\(name): mean deviation \(comparison.meanGapDeviation)")
        }
    }

    @Test("the largest logits at the last prompt position are within the noise floor of llama.cpp's own configurations",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func lastPositionLogits() throws {
        let run = try SmolLM2Run.require()
        var checked = 0
        for comparison in run.comparisons {
            guard let top = comparison.prompt.lastPositionTop, let noise = comparison.prompt.selfDifference else { continue }
            checked += 1
            let allowed = Self.noiseSlack * max(noise.cacheF16.max, noise.metal.max)
            let worst = top.map { abs(Double(comparison.firstLogits[$0.id]) - $0.logit) }.max() ?? 0
            #expect(worst <= allowed, "\(comparison.prompt.name): the ten largest logits differ by up to \(worst), allowed \(allowed)")
            #expect(argmax(comparison.firstLogits) == top[0].id, "\(comparison.prompt.name): the first token")
        }
        #expect(checked == 3, "three prompts carry raw logits")
    }

    @Test("greedy generation through the session continues as llama.cpp's does, or its first difference is a near tie",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func greedyContinuations() throws {
        let run = try SmolLM2Run.require()
        for comparison in run.comparisons {
            let prompt = comparison.prompt
            let backend = try CPUModel(weights: run.weights, capacity: prompt.promptIDs.count + run.model.steps)
            var session = try GenerationSession(backend: backend, tokenizer: run.tokenizer)
            let result = try session.generate(GenerationRequest(promptTokens: prompt.promptIDs, maxNewTokens: run.model.steps))
            let expected = prompt.continuation.ids

            let firstDifference: Int? = zip(result.tokens, expected).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                ?? (result.tokens.count == expected.count ? nil : min(result.tokens.count, expected.count))
            if let step = firstDifference {
                let flagged = comparison.disagreements.first { $0.step == step }
                #expect(flagged.map(Self.isNearTie) == true, "\(prompt.name): the sequences first differ at token \(step), and that is not a near tie")
                // Up to that step the two sequences are the same.
                #expect(Array(result.tokens.prefix(step)) == Array(expected.prefix(step)), "\(prompt.name)")
            } else {
                #expect(result.tokens == expected, "\(prompt.name)")
                #expect(result.finishReason == (prompt.continuation.finish == "eos" ? .eos : .length), "\(prompt.name)")
                #expect(result.text == (try run.tokenizer.decode(expected)), "\(prompt.name): the text is llama.cpp's")
            }
            #expect(result.tokens.count >= 1 && !result.text.isEmpty)
        }
    }

    @Test("three of the four prompts give exactly llama.cpp's 32 tokens, and the chat prompt gives its seven first",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func exactMatches() throws {
        // The exit criterion of M4 in its plainest form. The tolerance of the tests above allows a near tie to end the
        // agreement, and this one records how much of that allowance was used: none of it for the three long prompts.
        let run = try SmolLM2Run.require()
        for comparison in run.comparisons where comparison.prompt.continuation.finish == "length" {
            #expect(comparison.disagreements.isEmpty, "\(comparison.prompt.name) is not an exact match")
        }
        let chat = try #require(run.comparisons.first { $0.prompt.name == "chat-turn" })
        #expect(chat.disagreements.allSatisfy { $0.step == chat.prompt.continuation.ids.count },
                "the chat prompt may differ only at its final step, where llama.cpp stops")
    }

    @Test("`swiftinfer generate` on SmolLM2: the text is llama.cpp's, and the report says what ran and what it cost",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func generateCommand() throws {
        let run = try SmolLM2Run.require()
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        var options = GenerateOptions(prompt: "Once upon a time")
        options.maxTokens = 12
        var text = ""
        let report = try runGenerate(path: url.path, options: options) { text += $0 }

        let golden = try #require(run.model.prompts.first { $0.name == "once-upon-a-time" })
        #expect(text == (try run.tokenizer.decode(Array(golden.continuation.ids.prefix(12)))))
        #expect(report.contains("SmolLM2-135M-Instruct-Q8_0.gguf (llama, 30 blocks, tied output head)"), "\(report)")
        #expect(report.contains("16 positions"), "the cache holds the 4 prompt tokens and the limit of 12:\n\(report)")
        #expect(report.contains("4 tokens in") && report.contains("11 steps in"), "\(report)")
        #expect(report.contains("length after 12 generated tokens") && report.contains("greedy"), "\(report)")
    }
}
