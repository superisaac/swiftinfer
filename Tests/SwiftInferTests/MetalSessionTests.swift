// M5 tests, part 5: the commands on the Metal backend (`generate --backend metal`, `bench`, `check`) and the traffic model behind
// the ceiling that `bench` prints (course P044, P047; plan sections 7.10 and 10).
//
// Everything here runs on tiny models, so it needs no model file. The same commands on SmolLM2 are in MetalRealModelTests.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M5 · generate, bench and check on the Metal backend")
struct MetalSessionTests {
    private static let toy = TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true)

    private static func withTinyFile<Result>(_ spec: TinyModelSpec = toy, _ body: (String) throws -> Result) throws -> Result {
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("tiny.gguf")
            try Data(TinyModel(spec).builder.build().bytes).write(to: url)
            return try body(url.path)
        }
    }

    /// The left-hand labels of a report, in order.
    private static func labels(_ report: String) -> [String] {
        report.split(separator: "\n").map { String($0.prefix(14)).trimmingCharacters(in: .whitespaces) }
    }

    // MARK: generate

    @Test("generate on the Metal backend writes the CPU backend's text, and each report names the backend that ran",
          arguments: [1, 2, 3, 4])
    func generateMatchesTheCPU(seed: UInt64) throws {
        try Self.withTinyFile(TinyModelSpec(vocabulary: 266, seed: seed, includeToyTokenizer: true)) { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 12
            var cpuText = "", gpuText = ""
            options.backend = .cpu
            let cpuReport = try runGenerate(path: path, options: options) { cpuText += $0 }
            options.backend = .metal
            let gpuReport = try runGenerate(path: path, options: options) { gpuText += $0 }
            #expect(!gpuText.isEmpty && gpuText == cpuText, "seed \(seed)")

            #expect(gpuReport.contains("metal: ") && gpuReport.contains("one command buffer per token") && !gpuReport.contains("cpu:"),
                    "a Metal run is never called a CPU run:\n\(gpuReport)")
            #expect(cpuReport.contains("cpu:") && !cpuReport.localizedCaseInsensitiveContains("metal"), "a CPU run is never called a Metal run")
            #expect(gpuReport.contains("without a copy"), "the weights are bound, not copied:\n\(gpuReport)")
            // The Metal report is the CPU report plus the two rows that only a GPU has.
            let cpuLabels = Self.labels(cpuReport), gpuLabels = Self.labels(gpuReport)
            #expect(Set(gpuLabels).subtracting(cpuLabels) == ["shaders", "weights"], "\(gpuLabels) against \(cpuLabels)")
            #expect(gpuLabels.filter { cpuLabels.contains($0) } == cpuLabels, "the shared rows come in the same order")
            // The cache is the same size on both backends: the same positions and the same bytes.
            func row(_ label: String, in report: String) -> String { report.split(separator: "\n").first { $0.hasPrefix(label) }.map(String.init) ?? "" }
            #expect(!row("KV cache", in: cpuReport).isEmpty && row("KV cache", in: gpuReport) == row("KV cache", in: cpuReport),
                    "\(row("KV cache", in: gpuReport)) against \(row("KV cache", in: cpuReport))")
        }
    }

    @Test("a Q4_0 model is refused on the Metal backend before any text is written, and still runs on the CPU backend")
    func quantizedModelRefused() throws {
        try Self.withTinyFile(TinyModelSpec(vocabulary: 266, matrixType: .q4_0, seed: 3, includeToyTokenizer: true)) { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 4
            options.backend = .metal
            var emitted = ""
            do {
                _ = try runGenerate(path: path, options: options) { emitted += $0 }
                Issue.record("a Q4_0 model was run on the GPU, which has no kernel for it")
            } catch let error as MetalError {
                guard case .unsupported(let reason) = error else {
                    Issue.record("expected an 'unsupported' error, got \(error)")
                    return
                }
                #expect(reason.contains("Q4_0") && reason.contains("blk.0."), "\(reason)")
            } catch {
                Issue.record("expected a MetalError, got \(error)")
            }
            #expect(emitted.isEmpty)
            options.backend = .cpu
            let report = try runGenerate(path: path, options: options) { emitted += $0 }
            #expect(!emitted.isEmpty && report.contains("cpu:"))
        }
    }

    // MARK: bench

    @Test("bench labels every figure as measured or modeled, keeps the GPU's time apart from the wall time, and ends with a parity verdict")
    func benchOnMetal() throws {
        try Self.withTinyFile { path in
            var options = BenchOptions()
            options.prompt = "Hi"
            options.decodeTokens = 6
            options.backend = .metal
            let report = try runBench(path: path, options: options)
            for label in ["model", "backend", "shaders", "build", "load", "KV cache", "prompt", "first run", "second run", "decode",
                          "per token", "weights", "KV traffic", "bandwidth", "probe", "ceiling", "parity"] {
                #expect(Self.labels(report).contains(label), "no '\(label)' row:\n\(report)")
            }
            func row(_ label: String) -> String { report.split(separator: "\n").first { $0.hasPrefix(label) }.map(String.init) ?? "" }
            for label in ["first run", "second run", "decode", "per token", "probe"] {
                #expect(row(label).contains("[measured]") && !row(label).contains("[modeled"), "\(label): \(row(label))")
            }
            for label in ["weights", "KV traffic", "ceiling"] {
                #expect(row(label).contains("[modeled"), "\(label): \(row(label))")
            }
            #expect(row("bandwidth").contains("modeled bytes / measured GPU time"), "\(row("bandwidth"))")
            #expect(row("parity").contains("PASS") && !report.contains("FAIL"), "\(row("parity"))")
            #expect(row("backend").contains("metal:") && row("per token").contains("GPU busy"))
            #expect(!report.contains("the two runs generated different tokens"), "greedy decoding of an unchanged model repeats itself")
            #expect(report.hasSuffix("\n") && !report.contains("\t"))
        }
    }

    @Test("the statistics of a series of step times: the total, the mean, the upper median, the fastest and the slowest; none for an empty series")
    func stepStatistics() {
        // Powers of two, so that every sum and quotient below is exact.
        let even = StepStatistics([0.5, 0.125, 0.25, 0.125])
        #expect(even.count == 4 && even.total == 1.0 && even.mean == 0.25 && even.median == 0.25 && even.fastest == 0.125 && even.slowest == 0.5)
        let odd = StepStatistics([0.5, 0.125, 0.25])
        #expect(odd.count == 3 && odd.total == 0.875 && abs(odd.mean - 0.875 / 3) < 1e-15 && odd.median == 0.25)
        #expect(odd.fastest == 0.125 && odd.slowest == 0.5)
        let single = StepStatistics([2])
        #expect(single.count == 1 && single.total == 2 && single.mean == 2 && single.median == 2 && single.fastest == 2 && single.slowest == 2)
        let none = StepStatistics([])
        #expect(none.count == 0 && none.total == 0 && none.mean == 0 && none.median == 0 && none.fastest == 0 && none.slowest == 0)
    }

    @Test("bench on the CPU has no GPU rows, and says what its bandwidth figure is made of")
    func benchOnCPU() throws {
        try Self.withTinyFile { path in
            var options = BenchOptions()
            options.prompt = "Hi"
            options.decodeTokens = 4
            options.backend = .cpu
            let report = try runBench(path: path, options: options)
            for label in ["shaders", "per token", "probe", "ceiling", "parity"] {
                #expect(!Self.labels(report).contains(label), "'\(label)' is a GPU row:\n\(report)")
            }
            #expect(report.contains("cpu:") && !report.localizedCaseInsensitiveContains("metal"))
            #expect(report.contains("modeled bytes / measured wall time"), "\(report)")
        }
    }

    @Test("bench says FAIL in its parity row when the Metal model is out of tolerance, and PASS only when it is not")
    func benchParityCanFail() throws {
        try Self.withTinyFile { path -> Void in
            var options = BenchOptions()
            options.prompt = "Hi"
            options.decodeTokens = 3
            options.backend = .metal
            options.parityTolerance = CaptureTolerance(absolute: 0, relative: 0)
            let report = try runBench(path: path, options: options)
            let parity = report.split(separator: "\n").first { $0.hasPrefix("parity") }.map(String.init) ?? ""
            #expect(parity.contains("FAIL:") && !parity.contains("PASS") && parity.contains("first divergence at"), "\(parity)")
        }
    }

    @Test("the parity row of bench compares the first four prompt tokens of a long prompt, and says how many captures that is")
    func benchParityTokenCount() throws {
        try Self.withTinyFile { path -> Void in
            let tokenizer = try Tokenizer(file: try GGUFFile(path: path))
            let prompt = "Hi there, Hi there"
            let promptTokens = try tokenizer.encode(prompt, addSpecial: true, parseSpecial: true).count
            #expect(promptTokens >= 9, "the prompt must be much longer than the four tokens that are compared: \(promptTokens)")

            var options = BenchOptions()
            options.prompt = prompt
            options.decodeTokens = 2
            options.backend = .metal
            let report = try runBench(path: path, options: options)
            let parity = report.split(separator: "\n").first { $0.hasPrefix("parity") }.map(String.init) ?? ""
            // The tiny model has 2 blocks, so a position has 3 + 9 * 2 = 21 captures.
            #expect(parity.contains("the first 4 prompt tokens") && parity.contains("all 84 captures of 4 positions"), "\(parity)")
        }
    }

    @Test("bench refuses what it cannot measure: no decode steps, a zero context, a prompt that does not fit")
    func benchRefusals() throws {
        try Self.withTinyFile { path -> Void in
            var none = BenchOptions()
            none.decodeTokens = 0
            #expect(throws: SessionError.invalidMaxTokens(0)) { try runBench(path: path, options: none) }
            var zero = BenchOptions()
            zero.contextLength = 0
            #expect(throws: GenerateError.invalidContext(0)) { try runBench(path: path, options: zero) }
            var small = BenchOptions()
            small.prompt = "Hello there"
            small.contextLength = 3
            #expect(throws: SessionError.self) { try runBench(path: path, options: small) }
            var q4 = BenchOptions()
            q4.backend = .metal
            try Self.withTinyFile(TinyModelSpec(vocabulary: 266, matrixType: .q4_0, seed: 3, includeToyTokenizer: true)) { quantized -> Void in
                #expect(throws: MetalError.self) { try runBench(path: quantized, options: q4) }
            }
        }
    }

    // MARK: check

    @Test("check runs every kernel against the CPU, and with a model file compares the whole model, capture by capture")
    func checkReports() throws {
        let kernels = try checkReport()
        #expect(kernels.passed && kernels.text.contains("all 36 kernel checks pass"), "\(kernels.text)")
        #expect(kernels.text.contains("embed_row_f32") && kernels.text.contains("attention_decode") && kernels.text.contains("gemv_q8_0"))
        #expect(!kernels.text.contains("FAIL") && !kernels.text.contains("Model "), "no model file was given")

        try Self.withTinyFile { path in
            let outcome = try checkReport(modelPath: path, prompt: "Hi there", maxTokens: 5)
            #expect(outcome.passed, "\(outcome.text)")
            #expect(outcome.text.contains("5 positions through the CPU model and the Metal model"), "\(outcome.text)")
            // 5 positions of a 2-block model: 5 * (3 + 9 * 2) captures.
            #expect(outcome.text.contains("all 105 captures of 5 positions are within tolerance"), "\(outcome.text)")
        }
        try Self.withTinyFile(TinyModelSpec(vocabulary: 266, matrixType: .q4_0, seed: 3, includeToyTokenizer: true)) { path -> Void in
            #expect(throws: MetalError.self) { try checkReport(modelPath: path) }
        }
    }

    @Test("check fails, and says where, when a kernel or the model is out of tolerance; either failing is enough")
    func checkCanFail() throws {
        let zero = CaptureTolerance(absolute: 0, relative: 0)
        // A zero allowance fails every kernel whose Float32 sums differ from the oracle's Double ones in any bit, and keeps the exact ones.
        let kernels = try checkReport(kernelTolerance: zero)
        #expect(!kernels.passed && kernels.text.contains("kernel checks FAIL: "), "\(kernels.text)")
        #expect(kernels.text.contains("FAIL") && !kernels.text.contains("all 36 kernel checks pass"))
        let failing = kernels.text.split(separator: "\n").filter { $0.hasSuffix("FAIL") }
        #expect(failing.count > 10 && failing.count < 36, "some kernels are exact and some are not: \(failing.count) fail")
        #expect(failing.contains { $0.contains("gemv_f32") } && !failing.contains { $0.contains("embed_row_f32") }, "\(kernels.text)")

        try Self.withTinyFile { path -> Void in
            // The kernels pass and the model does not: the verdict is a fail, and the text says both things.
            let model = try checkReport(modelPath: path, prompt: "Hi there", maxTokens: 4, modelTolerance: zero)
            #expect(!model.passed && model.text.contains("all 36 kernel checks pass") && model.text.contains("first divergence at"), "\(model.text)")
            // The model passes and a kernel does not: also a fail.
            let kernel = try checkReport(modelPath: path, prompt: "Hi there", maxTokens: 4, kernelTolerance: zero)
            #expect(!kernel.passed && kernel.text.contains("within tolerance"), "\(kernel.text)")
        }
    }

    @Test("check prints the allowance it applied, so that a pass or a fail can be read against it, and not the default")
    func checkPrintsItsAllowance() throws {
        let standard = CaptureTolerance.standard
        let defaults = try checkReport()
        #expect(defaults.text.contains("within \(standard.absolute) + \(standard.relative) * |expected| of the CPU value"), "\(defaults.text)")

        let kernelTolerance = CaptureTolerance(absolute: 0.5, relative: 0.25)
        let modelTolerance = CaptureTolerance(absolute: 0.75, relative: 0.125, vectorRelative: 0.0625)
        try Self.withTinyFile { path -> Void in
            let outcome = try checkReport(
                modelPath: path, prompt: "Hi there", maxTokens: 2, kernelTolerance: kernelTolerance, modelTolerance: modelTolerance)
            #expect(outcome.text.contains("within 0.5 + 0.25 * |expected| of the CPU value"), "\(outcome.text)")
            #expect(
                outcome.text.contains("tolerance per element: 0.75 + 0.125 * |expected| + 0.0625 * (largest |expected| of the vector)"),
                "\(outcome.text)")
        }
    }

    // MARK: The scratch plan

    @Test("the scratch plan sizes every activation from the model's shape, and the buffers allocated are exactly the plan",
          arguments: [TinyModelSpec(), TinyModelSpec(kvHeads: 4, ropeDimensions: 4), TinyModelSpec(vocabulary: 50, keyLength: 16)])
    func scratchPlan(spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        let config = weights.config
        let plan = ScratchPlan(config: config, vocabulary: weights.vocabularySize)
        // By hand, from the spec: x, xn, qn, kn, q, k, v, attended, projected, gate, up, hidden, logits, cosines, sines.
        let rotated = spec.ropeDimensions ?? spec.headDimension
        let expected = [spec.embedding, spec.embedding, spec.queryWidth, spec.keyValueWidth, spec.queryWidth, spec.keyValueWidth,
                        spec.keyValueWidth, spec.queryWidth, spec.embedding,
                        spec.feedForward, spec.feedForward, spec.feedForward, spec.vocabulary, rotated / 2, rotated / 2]
        #expect(plan.floatCounts == expected)
        #expect(plan.totalBytes == expected.reduce(0, +) * 4)

        let buffers = try ScratchBuffers(plan: plan, context: try MetalContext())
        let all = [buffers.x, buffers.xn, buffers.qn, buffers.kn, buffers.q, buffers.k, buffers.v, buffers.attended, buffers.projected,
                   buffers.gate, buffers.up, buffers.hidden, buffers.logits, buffers.cosines, buffers.sines]
        #expect(all.map { $0.length / 4 } == expected, "each buffer holds what its role needs, no more and no less")
        #expect(all.reduce(0) { $0 + $1.length } == plan.totalBytes)
        #expect(Set(all.map { $0.gpuAddress }).count == all.count, "no two roles share a buffer: a kernel never reads what it writes")
    }

    // MARK: The traffic model

    @Test("the traffic model counts every weight matrix once, the norms, the output matrix and one embedding row, and per position K and V",
          arguments: [(GGMLType.f32, false), (.f32, true), (.q8_0, false), (.q8_0, true)])
    func trafficOfATinyModel(type: GGMLType, tied: Bool) throws {
        let spec = TinyModelSpec(blocks: 3, matrixType: type, tiedHead: tied)
        let traffic = try TinyModel(spec).weights().trafficModel
        // 32 wide, 4 heads and 2 KV heads of 8 features, a feed-forward of 64, a vocabulary of 40.
        func bytes(_ elements: Int) -> Int { type == .f32 ? elements * 4 : elements / 32 * 34 }
        let matrices = 32 * 32 + 16 * 32 + 16 * 32 + 32 * 32 + 3 * 64 * 32        // q, k, v, output, gate, up, down
        let perLayer = bytes(matrices) + 2 * 32 * 4
        let expected = 3 * perLayer + 32 * 4 + bytes(40 * 32) + bytes(32)       // + final norm, output matrix, one embedding row
        #expect(traffic.weightBytes == expected, "\(type.name), tied \(tied)")
        #expect(traffic.kvBytesPerPosition == 2 * 3 * 2 * 8 * 4)
        #expect(traffic.bytesPerToken(contextLength: 0) == expected)
        #expect(traffic.bytesPerToken(contextLength: 10) == expected + 10 * 384, "the context term is linear")
    }
}
