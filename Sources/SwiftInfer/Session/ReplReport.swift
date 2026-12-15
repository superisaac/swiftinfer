// `swiftinfer repl`: an interactive, ollama-like REPL whose replies stream token by token.
//
// Course: none for the REPL; plan sections 7.3, 7.9 and 7.10, decision D-4. M6's `chat` is the pipeline REPL: one line in, one
// complete reply out. This command is the interactive one: it writes every piece of the reply as the session produces it, offers
// a small command set (`/help`, `/show`, `/set`, `/clear`, `/bye`), accepts multiline messages between `"""` lines, and prints
// prompts only when the caller says the terminal is interactive.
//
// Standard output carries only the assistant's streamed text, exactly as in `chat`, so redirecting it still produces a clean
// answer. The header, prompts, per-turn statistics and errors go to standard error.

import Foundation

public struct ReplOptions: Sendable {
    /// nil: the preset is inferred from the model's architecture (SmolLM2 for `llama`, OLMoE for `olmoe`).
    public var preset: ChatPreset?
    /// The limit for one reply; `/set max-tokens N` changes it for the following turns.
    public var maxTokens = 256
    public var sampling = SamplingParams()
    /// nil: the model's trained context, cut to what the Metal attention kernel runs if the backend is Metal.
    public var contextLength: Int?
    public var backend = BackendKind.cpu
    /// The ablation (M6): false recomputes the whole conversation for every token.
    public var usesCache = true
    /// An optional system message, kept across `/clear`.
    public var system: String?

    public init() {}
}

/// The parameters `/set` can change, and `/show` prints.
struct ReplSettings: Equatable, Sendable {
    var maxTokens: Int
    var sampling: SamplingParams

    init(options: ReplOptions) {
        maxTokens = options.maxTokens
        sampling = options.sampling
    }
}

enum ReplCommand: Equatable {
    case help
    case show
    case clear
    case quit
    case set(key: String, value: String)
    case unknown(String)
}

enum ReplSettingError: Error, Equatable, CustomStringConvertible {
    case unknownSetting(String)
    case invalidValue(setting: String, value: String, expected: String)

    var description: String {
        switch self {
        case .unknownSetting(let key):
            return "unknown setting '\(key)'; use temperature, top-k, top-p, seed or max-tokens"
        case .invalidValue(let setting, let value, let expected):
            return "\(setting) needs \(expected), but got '\(value)'"
        }
    }
}

/// A slash line as a command. Everything else is user text.
func parseReplCommand(_ line: String) -> ReplCommand {
    let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
    let parts = trimmed.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
    guard let name = parts.first else { return .unknown(trimmed) }
    switch name.lowercased() {
    case "/bye", "/exit", "/quit": return .quit
    case "/clear", "/reset": return .clear
    case "/help", "/?": return .help
    case "/show": return .show
    case "/set":
        guard parts.count >= 3 else { return .unknown(trimmed) }
        return .set(key: parts[1].lowercased(), value: parts.dropFirst(2).joined(separator: " "))
    default:
        return .unknown(trimmed)
    }
}

/// Applies one `/set key value`, validating the whole result before changing `settings`.
func applyReplSetting(key rawKey: String, value rawValue: String, to settings: inout ReplSettings) throws {
    let key = rawKey.lowercased()
    let value = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
    let lowered = value.lowercased()
    var candidate = settings
    switch key {
    case "temperature", "temp":
        guard let number = Double(value) else {
            throw ReplSettingError.invalidValue(setting: "temperature", value: value, expected: "a number (0 is greedy)")
        }
        candidate.sampling.temperature = number
    case "top-k":
        if lowered == "off" || lowered == "none" {
            candidate.sampling.topK = nil
        } else {
            guard let number = Int(value), number >= 0 else {
                throw ReplSettingError.invalidValue(
                    setting: "top-k", value: value, expected: "a whole number of 0 or more (0 or off keeps every token)")
            }
            candidate.sampling.topK = number == 0 ? nil : number
        }
    case "top-p":
        if lowered == "off" || lowered == "none" {
            candidate.sampling.topP = nil
        } else {
            guard let number = Double(value) else {
                throw ReplSettingError.invalidValue(setting: "top-p", value: value, expected: "a number above 0 and at most 1")
            }
            candidate.sampling.topP = number
        }
    case "seed":
        guard let seed = UInt64(value) else {
            throw ReplSettingError.invalidValue(setting: "seed", value: value, expected: "a non-negative whole number")
        }
        candidate.sampling.seed = seed
    case "max-tokens":
        guard let number = Int(value), number >= 0 else {
            throw ReplSettingError.invalidValue(setting: "max-tokens", value: value, expected: "a whole number of 0 or more")
        }
        candidate.maxTokens = number
    default:
        throw ReplSettingError.unknownSetting(key)
    }
    try candidate.sampling.validate()
    settings = candidate
}

/// Runs the interactive REPL. `readLine` returns nil at end of input; `emit` receives streamed reply text; `prompt` receives
/// the interactive markers (the CLI writes them to standard error only on a terminal); `report` receives the header, command
/// output and one statistics line per turn. Returns the transcript entries.
public func runRepl(
    path: String, options: ReplOptions,
    readLine: () -> String?,
    emit: (String) -> Void,
    prompt: (String) -> Void = { _ in },
    report: (String) -> Void
) throws -> [ChatTranscriptEntry] {
    if let context = options.contextLength, context < 1 { throw ChatCommandError.invalidContext(context) }
    guard options.maxTokens >= 0 else { throw SessionError.invalidMaxTokens(options.maxTokens) }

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
    report("repl          streaming replies; preset \(preset.rawValue); /help lists commands, /bye quits, \"\"\" opens multiline input")
    if let system = options.system { report("system        \(printable(system))") }

    var settings = ReplSettings(options: options)
    var entries: [ChatTranscriptEntry] = []

    func settingsLine() -> String {
        let topK = settings.sampling.topK.map(String.init) ?? "off"
        let topP = settings.sampling.topP.map { String(format: "%g", $0) } ?? "off"
        let temperature = settings.sampling.temperature == 0
            ? "0 (greedy)" : String(format: "%g", settings.sampling.temperature)
        return "settings      max-tokens \(settings.maxTokens); temperature \(temperature); top-k \(topK); top-p \(topP); seed \(settings.sampling.seed)"
    }

    func conversationLoop<Backend: DecoderBackend>(_ backend: Backend) throws {
        var chat = try ChatConversation(
            backend: backend, tokenizer: tokenizer, preset: preset, system: options.system)
        var turn = 0
        var multiline: [String]? = nil

        func runTurn(_ text: String) throws {
            turn += 1
            let clock = ContinuousClock()
            let start = clock.now
            var firstTokenSeconds: Double?
            let result = try chat.respond(
                to: text, maxNewTokens: settings.maxTokens, sampling: settings.sampling, usesCache: options.usesCache,
                onText: { piece in
                    if firstTokenSeconds == nil {
                        let duration = start.duration(to: clock.now)
                        firstTokenSeconds = Double(duration.components.seconds)
                            + Double(duration.components.attoseconds) / 1e18
                    }
                    if !piece.isEmpty { emit(piece) }
                    return true
                })
            if !result.result.trailingText.isEmpty { emit(result.result.trailingText) }
            emit("\n")
            let entry = ChatTranscriptEntry(
                turn: turn, userText: text, reply: result.reply, promptTokens: result.promptTokens,
                cachedTokens: result.cachedTokens, completionTokens: result.result.completionTokens,
                finishReason: result.result.finishReason,
                prefillSeconds: result.result.prefillSeconds, decodeSeconds: result.result.decodeSeconds,
                decodeSteps: result.result.decodeSteps)
            entries.append(entry)
            report(replTurnLine(entry, firstTokenSeconds: firstTokenSeconds))
        }

        while true {
            // Multiline mode: gather lines until a closing `"""` line, preserving blank lines and indentation.
            if var buffer = multiline {
                prompt("... ")
                guard let raw = readLine() else {
                    report("note          end of input inside a \"\"\" block; the unfinished message was not sent")
                    multiline = nil
                    break
                }
                if raw.trimmingCharacters(in: .whitespacesAndNewlines) == "\"\"\"" {
                    multiline = nil
                    let text = buffer.joined(separator: "\n")
                    if !text.isEmpty { try runTurn(text) }
                } else {
                    buffer.append(raw)
                    multiline = buffer
                }
                continue
            }

            prompt(">>> ")
            guard let raw = readLine() else { break }
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            if line == "\"\"\"" {
                multiline = []
                continue
            }
            if line.hasPrefix("/") {
                switch parseReplCommand(line) {
                case .quit:
                    return
                case .clear:
                    try chat.reset()
                    report("clear         the conversation and the cache are empty")
                case .help:
                    report("commands      /help, /show, /set KEY VALUE, /clear, /bye")
                    report("settings      KEY is temperature (or temp), top-k, top-p, seed or max-tokens")
                    report("multiline     enter \"\"\" on its own line, then text, then \"\"\" again")
                case .show:
                    report(settingsLine())
                    report("context       \(groupedDigits(capacity)) positions; cache \(options.usesCache ? "on" : "off"); backend \(options.backend.rawValue); preset \(preset.rawValue)")
                    if let system = options.system { report("system        \(printable(system))") }
                case .set(let key, let value):
                    do {
                        try applyReplSetting(key: key, value: value, to: &settings)
                        report("set           \(key) = \(value)")
                    } catch {
                        report("error         \(error)")
                    }
                case .unknown(let text):
                    report("note          unknown command \(printable(text)); use /help")
                }
                continue
            }
            try runTurn(raw)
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
    report("repl          \(entries.count) turn\(entries.count == 1 ? "" : "s")")
    return entries
}

/// The one-line statistics report of a streamed turn, with the time to the first streamed token.
func replTurnLine(_ entry: ChatTranscriptEntry, firstTokenSeconds: Double?) -> String {
    func rate(_ count: Int, _ seconds: Double) -> String {
        seconds > 0 ? String(format: "%.1f tokens/s", Double(count) / seconds) : "n/a"
    }
    let first = firstTokenSeconds.map { String(format: "first token %.2f s; ", $0) } ?? ""
    return String(
        format: "turn %-8d %d prompt tokens (%d reused, %d prefilled); %@prefill %.2f s; decode %d steps in %.2f s (%@); finish %@",
        entry.turn, entry.promptTokens, entry.cachedTokens, entry.prefilledTokens, first, entry.prefillSeconds,
        entry.decodeSteps, entry.decodeSeconds, rate(entry.decodeSteps, entry.decodeSeconds), entry.finishReason.rawValue)
}
