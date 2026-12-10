// `swiftinfer generate`: load a model, continue a prompt, stream the text, and report what it cost.
//
// The generated text goes to `emit` as it is produced (the CLI writes it to standard output); the returned string is the report
// (the CLI writes it to standard error), so that standard output holds the text and nothing else.
//
// Course: P044 and P047 (the honest report). Prefill and decode are timed separately and each is labelled by what it did: the
// backend's name is printed, a CPU run is never called a Metal run, and nothing here is a modeled number. The same code runs
// either backend (`DecoderBackend`); only the rows that describe the backend differ.

import Foundation

public enum BackendKind: String, CaseIterable, Sendable {
    case cpu
    case metal
}

public struct GenerateOptions: Sendable {
    public var prompt: String
    public var maxTokens = 64
    public var backend = BackendKind.cpu
    public var sampling = SamplingParams()
    /// The cache size in positions. nil: just enough for the prompt and `maxTokens`, at most the model's trained context.
    public var contextLength: Int?
    /// Recognize control tokens such as `<|im_start|>` in the prompt text (as `llama-cli` does).
    public var parseSpecial = true
    /// Write control tokens into the output.
    public var renderSpecial = false
    /// Keep the KV cache (the default) or recompute the full prefix at every step (the M6 ablation).
    public var usesCache = true
    /// Print every layer's routing decision and an expert-usage histogram at the end (plan 7.7, MoE only).
    public var traceMoE = false

    public init(prompt: String) {
        self.prompt = prompt
    }
}

public enum GenerateError: Error, Equatable, CustomStringConvertible {
    case invalidContext(Int)
    case traceWithoutExperts

    public var description: String {
        switch self {
        case .invalidContext(let value):
            return "--ctx \(value) is invalid: the context must hold at least one position"
        case .traceWithoutExperts:
            return "--trace-moe needs a mixture-of-experts model; this file is dense"
        }
    }
}

/// The `--trace-moe` section: one line per layer and token, then how often each expert was selected. Both are measured routing
/// facts, not estimates; a dense model never reaches here.
func moeTraceReport(_ routes: [MoERoute], config: ModelConfig) -> String {
    guard !routes.isEmpty else { return "" }
    var lines: [String] = ["", "MoE routing (expert ids, most likely first, and their weights)"]
    for route in routes.sorted(by: { ($0.position, $0.layer) < ($1.position, $1.layer) }) {
        let ids = route.expertIDs.map(String.init).joined(separator: ",")
        let weights = route.weights.map { String(format: "%.4f", $0) }.joined(separator: ",")
        lines.append("  position \(route.position), layer \(route.layer): experts [\(ids)] weights [\(weights)]")
    }
    var usage = [Int](repeating: 0, count: config.expertCount)
    for route in routes { for expert in route.expertIDs { usage[expert] += 1 } }
    let total = usage.reduce(0, +)
    lines.append("")
    lines.append("expert usage over \(routes.count) routing decisions (\(total) selections):")
    for expert in usage.indices where usage[expert] > 0 {
        let share = total > 0 ? 100 * Double(usage[expert]) / Double(total) : 0
        lines.append(String(format: "  expert %2d: %6d selections (%5.2f%%)", expert, usage[expert], share))
    }
    return lines.joined(separator: "\n") + "\n"
}

/// Runs the whole command. Returns the report text.
public func runGenerate(path: String, options: GenerateOptions, emit: (String) -> Void) throws -> String {
    if let context = options.contextLength, context < 1 { throw GenerateError.invalidContext(context) }

    let clock = ContinuousClock()
    let loadStart = clock.now
    let file = try GGUFFile(path: path)
    let weights = try ModelWeights(file: file)
    let tokenizer = try Tokenizer(file: file)
    let promptTokens = try tokenizer.encode(options.prompt, addSpecial: true, parseSpecial: options.parseSpecial)
    let config = weights.config

    let needed = promptTokens.count + options.maxTokens
    let capacity = options.contextLength ?? max(1, min(config.contextLength, needed))

    switch options.backend {
    case .cpu:
        var model = try CPUModel(weights: weights, capacity: capacity)
        var traces: [MoERoute] = []
        if options.traceMoE {
            guard config.isMoE else { throw GenerateError.traceWithoutExperts }
            model.onMoE = { traces.append($0) }
        } else if config.isMoE {
            // Nothing to set up: the route is computed either way, and the report says how many experts are used per token.
        }
        let report = try generateAndReport(
            backend: model, layout: model.cache.layout,
            backendRows: [("backend", "cpu: the readable reference implementation, which favors clarity over speed")],
            path: path, options: options, weights: weights, tokenizer: tokenizer, promptTokens: promptTokens, capacity: capacity,
            clock: clock, loadStart: loadStart, emit: emit)
        return options.traceMoE ? report + moeTraceReport(traces, config: config) : report
    case .metal:
        let model = try MetalModel(weights: weights, capacity: capacity)
        let device = model.context.device.name
        return try generateAndReport(
            backend: model, layout: model.kvLayout,
            backendRows: [
                ("backend", "metal: \(device), one command buffer per token"),
                ("shaders", String(format: "compiled at start-up: library %.0f ms, pipelines %.0f ms",
                                   model.context.compileSeconds * 1000, model.pipelineSeconds * 1000)),
                ("weights", "\(formatByteCount(model.store.mappedBytes)): the mapped file itself, bound to the GPU without a copy (\(String(format: "%.1f", model.weightBufferSeconds * 1000)) ms)"),
            ],
            path: path, options: options, weights: weights, tokenizer: tokenizer, promptTokens: promptTokens, capacity: capacity,
            clock: clock, loadStart: loadStart, emit: emit)
    }
}

/// Runs the generation on `backend` and writes the report. Everything that is the same for both backends is here.
private func generateAndReport<Backend: DecoderBackend>(
    backend: Backend, layout: KVLayout, backendRows: [(String, String)], path: String, options: GenerateOptions, weights: ModelWeights,
    tokenizer: Tokenizer, promptTokens: [Int], capacity: Int, clock: ContinuousClock, loadStart: ContinuousClock.Instant,
    emit: (String) -> Void
) throws -> String {
    let config = weights.config
    var session = try GenerationSession(backend: backend, tokenizer: tokenizer)
    let loadSeconds = seconds(loadStart.duration(to: clock.now))

    let request = GenerationRequest(
        promptTokens: promptTokens, maxNewTokens: options.maxTokens, sampling: options.sampling,
        renderSpecial: options.renderSpecial, usesCache: options.usesCache)
    let result = try session.generate(request) { _, text in
        emit(text)
        return true
    }
    emit(result.trailingText)

    // The report
    func rate(_ count: Int, _ seconds: Double) -> String {
        seconds > 0 ? String(format: "%.1f tokens/s", Double(count) / seconds) : "n/a"
    }
    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 14, withPad: " ", startingAt: 0) + value) }
    let name = URL(fileURLWithPath: path).lastPathComponent
    row("model", "\(printable(name)) (\(config.architecture), \(config.blockCount) blocks, \(weights.outputIsTied ? "tied" : "separate") output head)")
    for (label, value) in backendRows { row(label, value) }
    row("load", String(format: "%.0f ms (the weights stay memory-mapped: pages are read as they are first used)", loadSeconds * 1000))
    row("KV cache", "\(groupedDigits(layout.capacity)) positions, \(formatByteCount(layout.budgetBytes)) (\(formatByteCount(layout.bytesPerPosition)) per position)")
    if capacity > config.contextLength {
        row("note", "the context of \(capacity) positions is longer than the \(config.contextLength) the model was trained on")
    }
    row("prompt", "\(promptTokens.count) token\(promptTokens.count == 1 ? "" : "s")")
    if options.usesCache {
        row("cache", "on: \(result.cachedTokens) prompt token\(result.cachedTokens == 1 ? "" : "s") reused, "
            + "\(promptTokens.count - result.cachedTokens) prefilled (plan 7.9)")
    } else {
        row("cache", "off (ablation): every step recomputes the whole prefix")
    }
    row("prefill", String(format: "%d tokens in %.2f s (%@)", promptTokens.count - result.cachedTokens, result.prefillSeconds,
                          rate(promptTokens.count - result.cachedTokens, result.prefillSeconds)))
    row("decode", String(format: "%d steps in %.2f s (%@)", result.decodeSteps, result.decodeSeconds, rate(result.decodeSteps, result.decodeSeconds)))
    row("finish", "\(result.finishReason.rawValue) after \(result.completionTokens) generated token\(result.completionTokens == 1 ? "" : "s")")
    // M6: what the attention kernel reads from the cache, modeled from the tensor sizes. Each step reads every visible position.
    let traffic = weights.trafficModel
    let kvBytes: Int
    let kvSteps: Int
    if options.usesCache {
        let positions = Array((promptTokens.count - result.cachedTokens)..<promptTokens.count)
            + Array(promptTokens.count..<(promptTokens.count + result.decodeSteps))
        kvBytes = traffic.kvBytesRead(positions: positions)
        kvSteps = positions.count
    } else {
        // Every decode step reruns the whole prefix, so the reads are quadratic in the sequence length.
        kvBytes = traffic.kvBytesReadFromScratch(promptTokens.count)
            + (0..<result.decodeSteps).reduce(0) { $0 + traffic.kvBytesReadFromScratch(promptTokens.count + $1 + 1) }
        kvSteps = promptTokens.count + (0..<result.decodeSteps).reduce(0) { $0 + promptTokens.count + $1 + 1 }
    }
    row("cache reads", "[modeled] \(formatByteCount(kvBytes)) over \(kvSteps) steps, "
        + "\(formatByteCount(traffic.kvBytesPerPosition)) per cached position")
    if options.sampling.temperature > 0 {
        // Everything that shaped the draw is listed, so that the report can be used to repeat the run.
        var settings = ["temperature \(options.sampling.temperature)"]
        if let topK = options.sampling.topK { settings.append("top-k \(topK)") }
        if let topP = options.sampling.topP { settings.append("top-p \(topP)") }
        settings.append("seed \(options.sampling.seed)")
        row("sampling", settings.joined(separator: ", "))
    } else {
        row("sampling", "greedy")
    }
    return lines.joined(separator: "\n") + "\n"
}

private func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}
