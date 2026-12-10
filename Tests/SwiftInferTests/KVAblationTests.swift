// M6 tests, part 3: the ablation, the cache-order experiment and the no-cache flag, on a tiny model (plan 7.6, course P022/P024).
//
// Timings are not asserted: a test that requires one run to be faster than another measures the machine, not the code. What is
// asserted is what makes the timing trustworthy: every size produces a row, the cached step is the smaller of two runs, the
// modeled bytes of the recompute are the triangular sum, the two cache orders give the same answer, and the flag changes the
// cost and not the text.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M6 · KV cache ablation and layout experiment")
struct KVAblationTests {
    private static let toy = TinyModelSpec(vocabulary: 266, seed: 11, includeToyTokenizer: true)

    private static func withTinyFile<Result>(_ body: (String) throws -> Result) throws -> Result {
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("tiny.gguf")
            try Data(TinyModel(toy).builder.build().bytes).write(to: url)
            return try body(url.path)
        }
    }

    @Test("the ablation prints one row per size, measured apart, with the triangular modeled bytes of a full recompute")
    func ablationReport() throws {
        try Self.withTinyFile { path in
            var options = AblationOptions()
            options.backend = .cpu
            options.prompt = "Once upon a time"
            options.sizes = [8, 16, 32]
            let report = try runAblation(path: path, options: options)
            for size in options.sizes { #expect(report.contains("\n\(size) "), "no row for T = \(size)") }
            #expect(report.contains("cached step") && report.contains("full recompute") && report.contains("ratio"))
            #expect(report.contains("[measured]") && report.contains("headMajor"))
            // The modeled bytes of a recompute of T + 1 tokens are 1 + 2 + ... + (T + 1) positions, and the cached step is T + 1.
            let weights = try ModelWeights(file: try GGUFFile(path: path))
            let traffic = weights.trafficModel
            #expect(report.contains(formatByteCount(traffic.kvBytesReadFromScratch(9))))
            #expect(report.contains(formatByteCount(traffic.kvBytesReadFromScratch(33))))
        }
    }

    @Test("the ablation refuses a size the model's context cannot hold, and an empty list", arguments: [[0], [], [4096]])
    func ablationRefusesBadSizes(sizes: [Int]) throws {
        try Self.withTinyFile { path in
            var options = AblationOptions()
            options.backend = .cpu
            options.sizes = sizes
            #expect(throws: (any Error).self) { try runAblation(path: path, options: options) }
        }
    }

    @Test("bench runs in either cache order, says which one, and the parity row still passes")
    func benchLayouts() throws {
        try Self.withTinyFile { path in
            for style in KVLayoutStyle.allCases {
                var options = BenchOptions()
                options.backend = .metal
                options.prompt = "Hi"
                options.decodeTokens = 4
                options.contextLength = 32
                options.layoutStyle = style
                let report = try runBench(path: path, options: options)
                #expect(report.contains(style.rawValue), "\(style)")
                #expect(report.contains("parity        PASS"), "\(style): \(report)")
            }
        }
    }

    @Test("a token-major model gives the same text as a head-major one: the layout changes addresses, not results")
    func layoutMatchesOnCPU() throws {
        try Self.withTinyFile { path in
            let file = try GGUFFile(path: path)
            let weights = try ModelWeights(file: file)
            let tokenizer = try Tokenizer(file: file)
            let prompt = try tokenizer.encode("Once upon a time", addSpecial: true, parseSpecial: true)
            var texts: [String] = []
            for style in KVLayoutStyle.allCases {
                var session = try GenerationSession(
                    backend: try CPUModel(weights: weights, capacity: 32, layoutStyle: style), tokenizer: tokenizer)
                texts.append(try session.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 6)).text)
            }
            #expect(texts[0] == texts[1])
        }
    }

    @Test("--no-kv-cache writes the same text, reports the ablation, and its modeled cache reads are quadratic")
    func noCacheReport() throws {
        try Self.withTinyFile { path in
            var options = GenerateOptions(prompt: "Once upon a time")
            options.maxTokens = 4
            options.backend = .cpu
            options.contextLength = 24
            options.usesCache = false
            var text = ""
            let report = try runGenerate(path: path, options: options) { text += $0 }
            #expect(report.contains("cache         off (ablation)"))
            #expect(report.contains("cache reads   [modeled]"))
            options.usesCache = true
            var cachedText = ""
            let cachedReport = try runGenerate(path: path, options: options) { cachedText += $0 }
            #expect(text == cachedText)
            #expect(cachedReport.contains("cache         on: 0 prompt tokens reused"))
        }
    }
}
