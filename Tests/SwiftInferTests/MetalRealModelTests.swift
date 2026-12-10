// M5 tests, part 6: SmolLM2 Q8_0 on the GPU (exit criteria of milestone M5, plan section 9).
//
//   - per-layer captures match the CPU oracle for all 30 layers, every kernel in order (verification layer 5);
//   - greedy tokens equal the CPU model's for 64 steps, for each of the four golden prompts;
//   - one command buffer per token, confirmed by a counter, and the number of kernels each token dispatches;
//   - the commands (`generate --backend metal`) give the CPU's text on the real file;
//   - the traffic model of `bench` gives the numbers worked out by hand from the header (plan section 10).
//
// The file is 144 MB and is never in git: every test here is skipped, with a message that says how to get it, when it is absent.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

/// SmolLM2, its tokenizer and the golden prompts, loaded once for every test of this file. The CPU model is not run here:
/// each test runs what it needs.
private enum SmolLM2OnGPU {
    struct Loaded {
        let path: String
        let weights: ModelWeights
        let tokenizer: Tokenizer
        let prompts: [GenerationGoldens.Prompt]
    }

    static let loaded: Result<Loaded, any Error>? = {
        guard let url = ModelFiles.fullURL(for: .smolLM2Q8) else { return nil }
        return Result {
            let file = try GGUFFile(path: url.path)
            guard let model = try GenerationGoldens.load().models["smollm2"] else {
                throw ModelError.missingKey("the golden file has no smollm2 entry")
            }
            return Loaded(path: url.path, weights: try ModelWeights(file: file), tokenizer: try Tokenizer(file: file), prompts: model.prompts)
        }
    }()

    static func require() throws -> Loaded {
        try #require(loaded, ModelFiles.fullHint(.smolLM2Q8)).get()
    }
}

@Suite("M5 · SmolLM2 on the GPU against the CPU model", .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
struct MetalRealModelTests {
    /// The index of the first position where two token lists differ, or where the shorter one ends; nil if they are equal.
    private static func firstDifference(_ a: [Int], _ b: [Int]) -> Int? {
        for (index, pair) in zip(a, b).enumerated() where pair.0 != pair.1 { return index }
        return a.count == b.count ? nil : min(a.count, b.count)
    }

    @Test("P042 · all 273 captures of every position of a 36-token run agree with the CPU model: 30 layers, every kernel in order")
    func thirtyLayersOfCaptures() throws {
        let loaded = try SmolLM2OnGPU.require()
        let prompt = try #require(loaded.prompts.first)
        let tokens = prompt.promptIDs + prompt.continuation.ids
        #expect(tokens.count == 36, "the first golden prompt is 4 tokens and its continuation 32")
        let report = try compareMetalWithCPU(weights: loaded.weights, tokens: tokens)
        #expect(report.isWithinTolerance, "\(report.summary)")
        #expect(CaptureName.sequence(layerCount: 30).count == 273)
        #expect(report.captureCount == tokens.count * 273)
        // Headroom: the closest capture, over all 9,828, uses a fraction of its allowance.
        let worst = try #require(report.worst)
        #expect(worst.difference.worstRatio < 0.5, "the closest is \(worst.difference.name) at position \(worst.position): \(worst.difference.worstRatio)")
    }

    @Test("P040 · 64 greedy tokens from each golden prompt are the CPU model's tokens, with one command buffer per token fed",
          arguments: ["once-upon-a-time", "capital-of-france", "python-function", "chat-turn"])
    func greedyEqualsTheCPU(name: String) throws {
        let loaded = try SmolLM2OnGPU.require()
        let prompt = try #require(loaded.prompts.first { $0.name == name })
        let capacity = prompt.promptIDs.count + 64
        let request = GenerationRequest(promptTokens: prompt.promptIDs, maxNewTokens: 64)

        var cpu = try GenerationSession(backend: try CPUModel(weights: loaded.weights, capacity: capacity), tokenizer: loaded.tokenizer)
        let context = try MetalContext()
        let model = try MetalModel(weights: loaded.weights, capacity: capacity, context: context)
        var gpu = try GenerationSession(backend: model, tokenizer: loaded.tokenizer)
        let expected = try cpu.generate(request)
        let actual = try gpu.generate(request)

        if let step = Self.firstDifference(actual.tokens, expected.tokens) {
            Issue.record("\(name): the GPU's tokens differ from the CPU's at generated token \(step): \(actual.tokens) against \(expected.tokens)")
        }
        #expect(actual.finishReason == expected.finishReason && actual.text == expected.text && actual.tokens.count > 0, "\(name)")
        // One command buffer per token fed to the model: the prompt, then every generated token except the last, which is never fed.
        #expect(context.commandBuffersCommitted == actual.promptTokens + actual.decodeSteps,
                "\(name): \(context.commandBuffersCommitted) command buffers for \(actual.promptTokens + actual.decodeSteps) tokens")
        #expect(model.lastDispatchCount == MetalModelTests.dispatches(blocks: 30), "1 + 16 * 30 + 2 kernels per token")
    }

    @Test("the number of kernels a token dispatches is 483, and a step commits exactly one command buffer, at the start and deep into a run")
    func dispatchesPerToken() throws {
        let loaded = try SmolLM2OnGPU.require()
        let context = try MetalContext()
        let model = try MetalModel(weights: loaded.weights, capacity: 40, context: context)
        #expect(context.commandBuffersCommitted == 0)
        for position in 0..<30 {
            _ = try model.step(token: 1 + position, position: position)
            #expect(context.commandBuffersCommitted == position + 1)
            #expect(model.lastDispatchCount == 483, "position \(position)")
        }
    }

    @Test("`generate --backend metal` writes the text of `--backend cpu` for a real prompt, and its report says what ran")
    func commandLineText() throws {
        let loaded = try SmolLM2OnGPU.require()
        var options = GenerateOptions(prompt: "Once upon a time")
        options.maxTokens = 32
        var cpuText = "", gpuText = ""
        options.backend = .cpu
        _ = try runGenerate(path: loaded.path, options: options) { cpuText += $0 }
        options.backend = .metal
        let report = try runGenerate(path: loaded.path, options: options) { gpuText += $0 }
        #expect(!gpuText.isEmpty && gpuText == cpuText)
        #expect(report.contains("metal: ") && report.contains("one command buffer per token") && !report.contains("cpu:"), "\(report)")
        #expect(report.contains("mapped file itself"), "the weights are bound to the GPU where they lie in the file:\n\(report)")
        #expect(report.contains("30 blocks") && report.contains("tied output head"))
    }

    @Test("the traffic model of the real file is the sum worked out by hand from the header, and the plan's 142.9 MB is its matrices")
    func traffic() throws {
        let loaded = try SmolLM2OnGPU.require()
        let traffic = loaded.weights.trafficModel
        // 30 blocks of 3,538,944 Q8_0 weights in seven matrices (3,760,128 bytes) and two F32 norms of 576, the tied output matrix of
        // 49,152 rows, the final norm, and one row of the embedding table.
        let matrices = 30 * 3_760_128
        let norms = 30 * 2 * 576 * 4 + 576 * 4
        let head = 49_152 * 576 / 32 * 34
        let row = 576 / 32 * 34
        #expect(matrices + head == 142_884_864, "the plan's 142.9 MB: layers plus the output matrix")
        #expect(traffic.weightBytes == matrices + head + norms + row && traffic.weightBytes == 143_026_020)
        #expect(traffic.kvBytesPerPosition == 46_080)
        #expect(traffic.bytesPerToken(contextLength: 69) == 143_026_020 + 69 * 46_080)
    }

    @Test("bench on the real file ends with a passing parity row, and its modeled ceiling sits above its measured decode rate")
    func benchOnTheRealFile() throws {
        let loaded = try SmolLM2OnGPU.require()
        var options = BenchOptions()
        options.decodeTokens = 8
        let report = try runBench(path: loaded.path, options: options)
        let parity = try #require(report.split(separator: "\n").first { $0.hasPrefix("parity") }, "\(report)")
        #expect(parity.contains("PASS") && !report.contains("FAIL"), "\(report)")
        let ceiling = try #require(report.split(separator: "\n").first { $0.hasPrefix("ceiling") }, "\(report)")
        #expect(ceiling.contains("[modeled]") && ceiling.contains("measured decode is"), "\(ceiling)")
        // The two figures in that row: the ceiling in tokens per second, and the measured share of it, which must be below 100%.
        // (Under shader validation the GPU is so slow that the share rounds to 0%, so zero is allowed.)
        let numbers = ceiling.split(whereSeparator: { !"0123456789.".contains($0) }).compactMap { Double($0) }
        #expect(numbers.count >= 2 && numbers[0] > 100 && numbers[1] >= 0 && numbers[1] < 100, "\(ceiling)")
    }

    @Test("the figures of a bench report agree with each other: a rate is a count over a time, and the bandwidth and the ceiling follow from the modeled bytes")
    func benchFiguresAgree() throws {
        let loaded = try SmolLM2OnGPU.require()
        var options = BenchOptions()
        options.decodeTokens = 64
        let report = try runBench(path: loaded.path, options: options)
        let promptCount = try loaded.tokenizer.encode(options.prompt, addSpecial: true, parseSpecial: true).count

        /// The numbers that the groups of `pattern` capture from the row that starts with `label`.
        func figures(_ label: String, _ pattern: String) throws -> [Double] {
            let line = try #require(report.split(separator: "\n").first { $0.hasPrefix(label) }.map(String.init), "no '\(label)' row:\n\(report)")
            let expression = try NSRegularExpression(pattern: pattern)
            let match = try #require(expression.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)), "'\(line)' does not match \(pattern)")
            return (1..<match.numberOfRanges).compactMap { index in Range(match.range(at: index), in: line).flatMap { Double(line[$0]) } }
        }
        func close(_ actual: Double, _ expected: Double, relative: Double, absolute: Double) -> Bool {
            abs(actual - expected) <= relative * abs(expected) + absolute
        }
        let n = "([0-9.]+)"

        // Each prefill rate is the prompt over its time. (Every figure is printed rounded, so every comparison has the rounding in it.)
        for label in ["first run", "second run"] {
            let prefill = try figures(label, "prefill (\\d+) tokens in \(n) ms \\(\(n) tokens/s\\)")
            #expect(prefill.count == 3 && Int(prefill[0]) == promptCount, "\(label): \(prefill)")
            #expect(close(prefill[2], prefill[0] / (prefill[1] / 1000), relative: 0.002, absolute: 0.1), "\(label): \(prefill)")
        }

        // The decode row: a rate is the steps over the total time, a mean is the total over the steps, and the mean lies between the extremes.
        let decode = try figures("decode", "(\\d+) steps in \(n) s = \(n) tokens/s; per token mean \(n) ms, median \(n) ms, fastest \(n) ms, slowest \(n) ms")
        #expect(decode.count == 7, "\(decode)")
        let (steps, total, rate, mean, median, fastest, slowest) = (decode[0], decode[1], decode[2], decode[3], decode[4], decode[5], decode[6])
        #expect(steps == 64)
        #expect(close(rate, steps / total, relative: 0.01, absolute: 0.2), "\(decode)")
        #expect(close(mean, total / steps * 1000, relative: 0.01, absolute: 0.01), "\(decode)")
        #expect(fastest <= median && median <= slowest && fastest <= mean && mean <= slowest, "\(decode)")

        // The part of the wait that is not GPU work is the wait minus the GPU's own time.
        let perToken = try figures("per token", "GPU busy \(n) ms .*commit to completion \(n) ms, of which \(n) ms is not GPU work")
        #expect(perToken.count == 3 && close(perToken[2], perToken[1] - perToken[0], relative: 0, absolute: 0.02), "\(perToken)")

        // The modeled traffic: the weights of the file, and the cache at the mean context (the prompt, half the decoded tokens, and the token being decoded).
        let traffic = loaded.weights.trafficModel
        let weights = try figures("weights", "\\] \(n) MB read per token")
        let cache = try figures("KV traffic", "; \(n) MB at the mean context of (\\d+) positions")
        #expect(weights.count == 1 && close(weights[0], Double(traffic.weightBytes) / 1e6, relative: 0, absolute: 0.051), "\(weights)")
        #expect(cache.count == 2 && Int(cache[1]) == promptCount + 64 / 2 + 1, "\(cache)")
        #expect(close(cache[0], Double(traffic.kvBytesPerPosition) * cache[1] / 1e6, relative: 0, absolute: 0.051), "\(cache)")

        // Bandwidth is those bytes over the GPU's own time (megabytes per millisecond are gigabytes per second); the ceiling is the same
        // bytes at the best bandwidth of the probe; the share is the measured rate over the ceiling.
        let modeledMegabytes = weights[0] + cache[0]
        let bandwidth = try figures("bandwidth", "\\] \(n) GB/s achieved")
        #expect(bandwidth.count == 1 && close(bandwidth[0], modeledMegabytes / perToken[0], relative: 0.01, absolute: 0.6),
                "\(bandwidth) against \(modeledMegabytes) MB in \(perToken[0]) ms")
        let probe = try figures("probe", "best \(n) GB/s, mean \(n) GB/s")
        let ceiling = try figures("ceiling", "\\] \(n) tokens/s: .*measured decode is \(n)% of it")
        #expect(probe.count == 2 && ceiling.count == 2 && close(ceiling[0], probe[0] * 1000 / modeledMegabytes, relative: 0.004, absolute: 1),
                "\(ceiling) against the probe \(probe) and \(modeledMegabytes) MB")
        #expect(close(ceiling[1], rate / ceiling[0] * 100, relative: 0.02, absolute: 0.51), "\(ceiling) against the rate \(rate)")
    }
}
