// `swiftinfer generate`: load a model, continue a prompt, stream the text, and report what it cost.
//
// The generated text goes to `emit` as it is produced (the CLI writes it to standard output); the returned string is the report
// (the CLI writes it to standard error), so that standard output holds the text and nothing else.
//
// Course: P044 and P047 (the honest report). Prefill and decode are timed separately and each is labelled by what it did: the
// backend's name is printed, a CPU run is never called a Metal run, and nothing here is a modeled number.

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

    public init(prompt: String) {
        self.prompt = prompt
    }
}

public enum GenerateError: Error, Equatable, CustomStringConvertible {
    case backendNotBuilt(BackendKind)
    case invalidContext(Int)

    public var description: String {
        switch self {
        case .backendNotBuilt(let kind):
            return "the \(kind.rawValue) backend is not built yet (it arrives with milestone M5); use --backend cpu"
        case .invalidContext(let value):
            return "--ctx \(value) is invalid: the context must hold at least one position"
        }
    }
}

/// Runs the whole command. Returns the report text.
public func runGenerate(path: String, options: GenerateOptions, emit: (String) -> Void) throws -> String {
    guard options.backend == .cpu else { throw GenerateError.backendNotBuilt(options.backend) }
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
    let model = try CPUModel(weights: weights, capacity: capacity)
    var session = try GenerationSession(backend: model, tokenizer: tokenizer)
    let loadSeconds = seconds(loadStart.duration(to: clock.now))

    let request = GenerationRequest(
        promptTokens: promptTokens, maxNewTokens: options.maxTokens, sampling: options.sampling, renderSpecial: options.renderSpecial)
    let result = try session.generate(request) { _, text in
        emit(text)
        return true
    }
    emit(result.trailingText)

    // The report
    func rate(_ count: Int, _ seconds: Double) -> String {
        seconds > 0 ? String(format: "%.1f tokens/s", Double(count) / seconds) : "n/a"
    }
    let layout = session.backend.cache.layout
    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 14, withPad: " ", startingAt: 0) + value) }
    let name = URL(fileURLWithPath: path).lastPathComponent
    row("model", "\(printable(name)) (\(config.architecture), \(config.blockCount) blocks, \(weights.outputIsTied ? "tied" : "separate") output head)")
    row("backend", "cpu: the readable reference implementation, which favors clarity over speed")
    row("load", String(format: "%.0f ms (the weights stay memory-mapped: pages are read as they are first used)", loadSeconds * 1000))
    row("KV cache", "\(groupedDigits(layout.capacity)) positions, \(formatByteCount(layout.budgetBytes)) (\(formatByteCount(layout.bytesPerPosition)) per position)")
    if capacity > config.contextLength {
        row("note", "the context of \(capacity) positions is longer than the \(config.contextLength) the model was trained on")
    }
    row("prompt", "\(promptTokens.count) token\(promptTokens.count == 1 ? "" : "s")")
    row("prefill", String(format: "%d tokens in %.2f s (%@)", promptTokens.count, result.prefillSeconds, rate(promptTokens.count, result.prefillSeconds)))
    row("decode", String(format: "%d steps in %.2f s (%@)", result.decodeSteps, result.decodeSeconds, rate(result.decodeSteps, result.decodeSeconds)))
    row("finish", "\(result.finishReason.rawValue) after \(result.completionTokens) generated token\(result.completionTokens == 1 ? "" : "s")")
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
