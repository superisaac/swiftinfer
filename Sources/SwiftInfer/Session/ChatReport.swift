// `swiftinfer chat`: a multi-turn conversation on standard input and output, with the report on standard error.
//
// Course: none for the REPL; plan sections 7.3, 7.9 and 7.10, decision D-4. The work is in `ChatConversation`; this file loads
// the model, sizes the cache, reads lines and formats the per-turn report. Prefix reuse is what makes the second turn cheap:
// the report prints how many prompt tokens were reused and how many were prefilled, so the effect is visible and can be tested
// from a transcript instead of trusted.
//
// Standard output carries only the assistant's text, so `swiftinfer chat FILE < turns.txt > replies.txt` is a usable filter.
// Everything else (the header, the per-turn counts, errors) goes to standard error.

import Foundation

public struct ChatOptions: Sendable {
    /// nil: the preset is inferred from the model's architecture (SmolLM2 for `llama`, OLMoE for `olmoe`).
    public var preset: ChatPreset?
    /// The limit for one reply.
    public var maxTokens = 256
    public var sampling = SamplingParams()
    /// nil: the model's trained context, cut to what the Metal attention kernel runs if the backend is Metal.
    public var contextLength: Int?
    public var backend = BackendKind.cpu
    /// The ablation (M6): false recomputes the whole conversation for every token.
    public var usesCache = true

    public init() {}
}

/// One completed turn of a chat, as the transcript records it.
public struct ChatTranscriptEntry: Equatable, Sendable {
    public let turn: Int
    public let userText: String
    public let reply: String
    public let promptTokens: Int
    public let cachedTokens: Int
    public var prefilledTokens: Int { promptTokens - cachedTokens }
    public let completionTokens: Int
    public let finishReason: FinishReason
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let decodeSteps: Int
}

public enum ChatCommandError: Error, Equatable, CustomStringConvertible {
    case invalidContext(Int)

    public var description: String {
        switch self {
        case .invalidContext(let value):
            return "--ctx \(value) is invalid: the context must hold at least one position"
        }
    }
}

/// Runs a whole chat. `readLine` returns nil at end of input; `emit` receives the assistant's text; `report` receives the
/// header and one line per turn (the CLI writes those to standard error). Returns the transcript, which a test can compare.
public func runChat(
    path: String, options: ChatOptions, readLine: () -> String?, emit: (String) -> Void, report: (String) -> Void
) throws -> [ChatTranscriptEntry] {
    if let context = options.contextLength, context < 1 { throw ChatCommandError.invalidContext(context) }

    let file = try GGUFFile(path: path)
    let weights = try ModelWeights(file: file)
    let tokenizer = try Tokenizer(file: file)
    let config = weights.config
    let preset = options.preset ?? ChatPreset.infer(architecture: config.architecture)
    let limit = options.backend == .metal ? min(config.contextLength, StepEncoder.maximumContext) : config.contextLength
    let capacity = options.contextLength ?? limit
    guard capacity >= 1 else { throw ChatCommandError.invalidContext(capacity) }
    let name = URL(fileURLWithPath: path).lastPathComponent
    report("model         \(printable(name)) (\(config.architecture), \(config.blockCount) blocks, tie\(weights.outputIsTied ? "d" : " not tied") output head)")
    report("chat          preset \(preset.rawValue); a blank line is ignored, /exit quits, /reset forgets the conversation")

    var entries: [ChatTranscriptEntry] = []

    func conversationLoop<Backend: DecoderBackend>(_ backend: Backend) throws {
        var chat = try ChatConversation(backend: backend, tokenizer: tokenizer, preset: preset)
        var turn = 0
        while let raw = readLine() {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            if line == "/exit" || line == "/quit" { break }
            if line == "/reset" {
                try chat.reset()
                report("reset         the conversation and the cache are empty")
                continue
            }
            if line.hasPrefix("/") {
                report("note          unknown command \(printable(line)); use /exit or /reset")
                continue
            }
            turn += 1
            let result = try chat.respond(
                to: raw, maxNewTokens: options.maxTokens, sampling: options.sampling, usesCache: options.usesCache)
            emit(result.reply + "\n")
            let entry = ChatTranscriptEntry(
                turn: turn, userText: raw, reply: result.reply, promptTokens: result.promptTokens,
                cachedTokens: result.cachedTokens, completionTokens: result.result.completionTokens,
                finishReason: result.result.finishReason,
                prefillSeconds: result.result.prefillSeconds, decodeSeconds: result.result.decodeSeconds,
                decodeSteps: result.result.decodeSteps)
            entries.append(entry)
            report(turnLine(entry))
        }
    }

    switch options.backend {
    case .cpu:
        let model = try CPUModel(weights: weights, capacity: capacity)
        report("backend       cpu: the readable reference implementation")
        report("KV cache      \(groupedDigits(capacity)) positions, \(formatByteCount(model.cache.layout.budgetBytes))"
            + " (\(formatByteCount(model.cache.layout.bytesPerPosition)) per position)")
        try conversationLoop(model)
    case .metal:
        let model = try MetalModel(weights: weights, capacity: capacity)
        report("backend       metal: \(model.context.device.name), one command buffer per token")
        report("KV cache      \(groupedDigits(capacity)) positions, \(formatByteCount(model.kvLayout.budgetBytes))"
            + " (\(formatByteCount(model.kvLayout.bytesPerPosition)) per position)")
        try conversationLoop(model)
    }
    report("chat          \(entries.count) turn\(entries.count == 1 ? "" : "s")")
    return entries
}

/// The one-line report of a turn, shared by `runChat` and its tests.
func turnLine(_ entry: ChatTranscriptEntry) -> String {
    func rate(_ count: Int, _ seconds: Double) -> String {
        seconds > 0 ? String(format: "%.1f tokens/s", Double(count) / seconds) : "n/a"
    }
    return String(
        format: "turn %-8d %d prompt tokens (%d reused, %d prefilled); prefill %.2f s; decode %d steps in %.2f s (%@); finish %@",
        entry.turn, entry.promptTokens, entry.cachedTokens, entry.prefilledTokens, entry.prefillSeconds,
        entry.decodeSteps, entry.decodeSeconds, rate(entry.decodeSteps, entry.decodeSeconds), entry.finishReason.rawValue)
}
