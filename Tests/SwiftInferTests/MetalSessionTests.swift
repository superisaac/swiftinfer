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

    @Test("M9 · a Q4_0 model runs on both backends and writes the same text")
    func quantizedModelRuns() throws {
        try Self.withTinyFile(TinyModelSpec(vocabulary: 266, matrixType: .q4_0, seed: 3, includeToyTokenizer: true)) { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 4
            var cpuText = "", gpuText = ""
            options.backend = .cpu
            _ = try runGenerate(path: path, options: options) { cpuText += $0 }
            options.backend = .metal
            let report = try runGenerate(path: path, options: options) { gpuText += $0 }
            #expect(!cpuText.isEmpty && cpuText == gpuText)
            #expect(report.contains("metal:"))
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
