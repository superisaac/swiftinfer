// `swiftinfer bench`: how fast does a model decode, and how close is that to what the memory allows (course P044 and P047).
//
// Reporting rules of the course, kept here: prefill and decode are reported apart; the first run, which pays for reading the
// weights from disk and for warming the GPU, is reported apart from a second run; what is measured and what is modeled are
// labeled as such, and a modeled number is never presented as a measurement. Time is measured with the monotonic clock around
// each step, and for the Metal backend also with the GPU's own clock for the command buffer, so that the time the GPU worked can
// be told from the time spent starting it and waiting for it.
//
// A debug build prints a warning: the library is optimized even then (D17), but the numbers of a release build are the ones to quote.

import Foundation

public struct BenchOptions: Sendable {
    public var prompt = "Once upon a time"
    /// How many tokens to decode after the prompt, in each of the two runs.
    public var decodeTokens = 128
    public var backend = BackendKind.metal
    public var contextLength: Int?
    /// What the parity row allows a Metal capture to differ from the CPU's by. The tests make it zero to see a failing row.
    public var parityTolerance = modelParityTolerance
    /// Head-major (the default) or token-major (M6's P024 experiment).
    public var layoutStyle: KVLayoutStyle = .headMajor

    public init() {}
}

/// The statistics of a series of step times. Internal, not private, so that a test can feed it a fixed series.
struct StepStatistics {
    let count: Int
    let total: Double
    let mean: Double
    let median: Double
    let fastest: Double
    let slowest: Double

    init(_ times: [Double]) {
        let sorted = times.sorted()
        count = times.count
        total = times.reduce(0, +)
        mean = count > 0 ? total / Double(count) : 0
        median = sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        fastest = sorted.first ?? 0
        slowest = sorted.last ?? 0
    }
}

/// One run of the prompt and then `decodeTokens` greedy tokens, timed step by step.
private struct BenchRun {
    var prefillSeconds = 0.0
    var decodeTimes: [Double] = []
    var gpuTimes: [Double] = []
    var encodeTimes: [Double] = []
    var waitTimes: [Double] = []
    var generated: [Int] = []
}

public func runBench(path: String, options: BenchOptions) throws -> String {
    if let context = options.contextLength, context < 1 { throw GenerateError.invalidContext(context) }
    guard options.decodeTokens >= 1 else { throw SessionError.invalidMaxTokens(options.decodeTokens) }

    let clock = ContinuousClock()
    let loadStart = clock.now
    let file = try GGUFFile(path: path)
    let weights = try ModelWeights(file: file)
    let tokenizer = try Tokenizer(file: file)
    let promptTokens = try tokenizer.encode(options.prompt, addSpecial: true, parseSpecial: true)
    guard !promptTokens.isEmpty else { throw SessionError.emptyPrompt }
    let config = weights.config
    let capacity = options.contextLength ?? max(1, min(config.contextLength, promptTokens.count + options.decodeTokens))
    guard promptTokens.count < capacity else { throw SessionError.promptTooLong(tokens: promptTokens.count, capacity: capacity) }
    let decodeTokens = min(options.decodeTokens, capacity - promptTokens.count)

    var runs: [BenchRun] = []
    var backendRows: [(String, String)] = []
    let layout: KVLayout
    var gpu: MetalModel?
    let loadSeconds: Double

    switch options.backend {
    case .cpu:
        var model = try CPUModel(weights: weights, capacity: capacity, layoutStyle: options.layoutStyle)
        layout = model.cache.layout
        loadSeconds = seconds(loadStart.duration(to: clock.now))
        backendRows = [("backend", "cpu: the readable reference implementation")]
        for _ in 0..<2 { runs.append(try benchRun(backend: &model, promptTokens: promptTokens, decodeTokens: decodeTokens, clock: clock) { nil }) }
    case .metal:
        let model = try MetalModel(weights: weights, capacity: capacity, layoutStyle: options.layoutStyle)
        gpu = model
        layout = model.kvLayout
        loadSeconds = seconds(loadStart.duration(to: clock.now))
        backendRows = [
            ("backend", "metal: \(model.context.device.name), one command buffer per token"),
            ("shaders", String(format: "library %.0f ms, pipelines %.0f ms (compiled at start-up)", model.context.compileSeconds * 1000, model.pipelineSeconds * 1000)),
        ]
        var backend = model
        for _ in 0..<2 {
            runs.append(try benchRun(backend: &backend, promptTokens: promptTokens, decodeTokens: decodeTokens, clock: clock) { model.lastStepTiming })
        }
    }

    // The report
    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 14, withPad: " ", startingAt: 0) + value) }
    func ms(_ seconds: Double) -> String { String(format: "%.2f ms", seconds * 1000) }
    func rate(_ count: Int, _ seconds: Double) -> String { seconds > 0 ? String(format: "%.1f tokens/s", Double(count) / seconds) : "n/a" }
    func megabytes(_ bytes: Int) -> String { String(format: "%.1f MB", Double(bytes) / 1e6) }

    let name = URL(fileURLWithPath: path).lastPathComponent
    row("model", "\(printable(name)) (\(config.architecture), \(config.blockCount) blocks, \(weights.outputIsTied ? "tied" : "separate") output head)")
    for (label, value) in backendRows { row(label, value) }
    #if DEBUG
    row("build", "DEBUG: quote the numbers of a release build (swift run -c release); the library is optimized either way (plan D17)")
    #else
    row("build", "release")
    #endif
    row("load", String(format: "%.0f ms", loadSeconds * 1000))
    row("KV cache", "\(groupedDigits(layout.capacity)) positions, \(formatByteCount(layout.budgetBytes)); \(layout.style.rawValue)")
    row("prompt", "\(promptTokens.count) token\(promptTokens.count == 1 ? "" : "s"), then \(decodeTokens) greedy tokens in each of two runs")

    let first = runs[0]
    let second = runs[1]
    lines.append("")
    row("first run", "[measured] prefill \(promptTokens.count) tokens in \(ms(first.prefillSeconds)) (\(rate(promptTokens.count, first.prefillSeconds))): "
        + "includes reading the weights from disk and warming the GPU")
    row("second run", "[measured] prefill \(promptTokens.count) tokens in \(ms(second.prefillSeconds)) (\(rate(promptTokens.count, second.prefillSeconds))): "
        + "prefill is the decode loop (plan D6), so it should match decode")
    let decode = StepStatistics(second.decodeTimes)
    row("decode", "[measured] \(decode.count) steps in \(String(format: "%.3f", decode.total)) s = \(rate(decode.count, decode.total)); "
        + "per token mean \(ms(decode.mean)), median \(ms(decode.median)), fastest \(ms(decode.fastest)), slowest \(ms(decode.slowest))")
    if first.generated != second.generated {
        row("note", "the two runs generated different tokens, which greedy decoding on an unchanged model must not do")
    }

    var gpuMean = 0.0
    if options.backend == .metal {
        let gpuStats = StepStatistics(second.gpuTimes)
        let encode = StepStatistics(second.encodeTimes)
        let wait = StepStatistics(second.waitTimes)
        gpuMean = gpuStats.mean
        row("per token", "[measured] GPU busy \(ms(gpuStats.mean)) (the GPU's own clock); encoding on the CPU \(ms(encode.mean)); "
            + "commit to completion \(ms(wait.mean)), of which \(ms(max(0, wait.mean - gpuStats.mean))) is not GPU work")
    }

    // Modeled traffic, set against measured time.
    let traffic = weights.trafficModel
    let meanContext = promptTokens.count + decodeTokens / 2 + 1
    let bytes = traffic.bytesPerToken(contextLength: meanContext)
    lines.append("")
    row("weights", "[modeled from the tensor sizes in the file] \(megabytes(traffic.weightBytes)) read per token")
    row("KV traffic", "[modeled] \(formatByteCount(traffic.kvBytesPerPosition)) per cached position; "
        + "\(megabytes(traffic.kvBytesPerPosition * meanContext)) at the mean context of \(meanContext) positions")
    let effectiveSeconds = options.backend == .metal ? gpuMean : decode.mean
    if effectiveSeconds > 0 {
        let label = options.backend == .metal ? "modeled bytes / measured GPU time" : "modeled bytes / measured wall time"
        row("bandwidth", String(format: "[%@] %.0f GB/s achieved", label, Double(bytes) / effectiveSeconds / 1e9))
    }
    if let model = gpu {
        let probe = try model.context.measureBandwidth(bytes: 512 << 20, runs: 5)
        let ceiling = Double(bytes) / (probe.bestGBps * 1e9)
        row("probe", String(format: "[measured] streaming read: best %.0f GB/s, mean %.0f GB/s (the same probe as metal-info)", probe.bestGBps, probe.meanGBps))
        row("ceiling", String(format: "[modeled] %.0f tokens/s: the modeled bytes at the probe's best bandwidth; measured decode is %.0f%% of it",
                              1 / ceiling, decode.total > 0 ? Double(decode.count) / decode.total * ceiling * 100 : 0))
    }

    // Parity status (plan layer 9): the Metal backend against the CPU oracle on the first tokens of this prompt.
    if let model = gpu {
        let compared = Array(promptTokens.prefix(4))
        let parity = try compareMetalWithCPU(weights: weights, tokens: compared, tolerance: options.parityTolerance, context: model.context)
        lines.append("")
        row("parity", (parity.isWithinTolerance ? "PASS: " : "FAIL: ") + "the first \(compared.count) prompt tokens against the CPU model: " + parity.summary)
    }
    return lines.joined(separator: "\n") + "\n"
}

/// Prefill and `decodeTokens` greedy steps on `backend`, timed. `timing` returns the Metal timing of the step that just ended.
private func benchRun<Backend: DecoderBackend>(
    backend: inout Backend, promptTokens: [Int], decodeTokens: Int, clock: ContinuousClock, timing: () -> StepTiming?
) throws -> BenchRun {
    var run = BenchRun()
    try backend.truncateCache(to: 0)
    let prefillStart = clock.now
    var logits: [Float] = []
    for (position, token) in promptTokens.enumerated() {
        logits = try backend.step(token: token, position: position)
    }
    run.prefillSeconds = seconds(prefillStart.duration(to: clock.now))
    for _ in 0..<decodeTokens {
        let token = ErrorMetrics.firstMaximum(logits)
        run.generated.append(token)
        let start = clock.now
        logits = try backend.step(token: token, position: backend.cachedLength)
        run.decodeTimes.append(seconds(start.duration(to: clock.now)))
        if let step = timing() {
            run.gpuTimes.append(step.gpuSeconds)
            run.encodeTimes.append(step.encodeSeconds)
            run.waitTimes.append(step.waitSeconds)
        }
    }
    return run
}

private func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}
