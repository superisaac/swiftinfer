// EngineHost: the one shared piece of mutable state behind the server (plan D13, R9, 7.11 and 7.12; M13, decision D19).
//
// A connection thread parses, validates, renders and tokenizes without touching the engine. Only the generation reaches it, through
// a mailbox (`EngineLoop`): one engine thread owns a `BatchScheduler`, which serves up to `slots` requests at once, one forward pass
// per step, and each connection thread waits for the tokens of its own request. Before M13 a lock let one request at a time into the
// model (D13). Now requests that arrive together share their forward passes, and a request that arrives while every slot is busy
// waits for its turn in the scheduler's queue. With one slot the behavior is the old one: requests run one after another.
//
// What a caller sees is what `GenerationSession` gave it: `generate` returns the session's result for the same request, and `onText`
// is called, on the caller's thread, for each token as the engine produces it.

import Foundation

public struct EngineInfo: Sendable {
    public let modelName: String
    public let architecture: String
    /// The positions one request can use: the capacity of one slot.
    public let contextLength: Int
    public let created: Int
    public let backend: String
    /// How many requests run at once, and the size of the KV cache that they share (every slot reserves `contextLength` positions).
    public let slots: Int
    public let kvCacheBytes: Int

    /// What is derived from the model (the context, the slots, the cache) is read from it, so that the two cannot disagree.
    public init(modelName: String, architecture: String, created: Int, backend: String, model: any BatchDecoderBackend) {
        self.modelName = modelName
        self.architecture = architecture
        self.created = created
        self.backend = backend
        contextLength = model.capacity
        slots = model.slotCount
        kvCacheBytes = model.kvLayout.budgetBytes
    }
}

public enum EngineHostError: Error, Equatable, CustomStringConvertible {
    case contextExceeded(prompt: Int, capacity: Int)
    case emptyPrompt
    case invalidSlots(Int)
    /// The engine was stopped while the request waited or ran.
    case shutDown

    public var description: String {
        switch self {
        case .contextExceeded(let prompt, let capacity):
            return "the prompt has \(prompt) tokens but the context holds \(capacity)"
        case .emptyPrompt: return "the conversation is empty"
        case .invalidSlots(let value): return "--slots \(value) is invalid: the server needs at least one slot"
        case .shutDown: return "the engine was shut down"
        }
    }
}

public final class EngineHost: Sendable {
    public let tokenizer: Tokenizer
    public let preset: ChatPreset
    public let info: EngineInfo
    public let defaultMaxTokens: Int
    private let capacity: Int
    private let loop: EngineLoop

    /// A host for any batch backend: the server's own constructor below, and the tests, which bring a tiny or a scripted one.
    public init(
        backend: any BatchDecoderBackend, tokenizer: Tokenizer, preset: ChatPreset,
        configuration: SchedulerConfiguration = SchedulerConfiguration(), info: EngineInfo, defaultMaxTokens: Int = 512
    ) throws {
        let scheduler = try BatchScheduler(backend: backend, tokenizer: tokenizer, configuration: configuration)
        self.tokenizer = tokenizer
        self.preset = preset
        self.info = info
        self.defaultMaxTokens = defaultMaxTokens
        capacity = backend.capacity
        loop = EngineLoop(scheduler: scheduler)
    }

    /// Slots when the caller does not say: the GPU batches, so four requests share its passes; the CPU model runs the slots of a step one
    /// after the other, so a second slot would only cost memory and it keeps one.
    public static func defaultSlots(for backend: BackendKind) -> Int { backend == .metal ? 4 : 1 }

    /// Loads `path` and starts the engine. `contextLength` is per request, so the KV cache is `slots` times what one request needs.
    /// `batchTokens` is the most tokens one forward pass takes; nil is 32, or the number of slots if that is more.
    public convenience init(
        path: String, backend: BackendKind, contextLength: Int?, preset requested: ChatPreset?,
        modelName requestedName: String? = nil, defaultMaxTokens: Int = 512,
        slots requestedSlots: Int? = nil, batchTokens requestedBudget: Int? = nil,
        prefillChunk: Int = SchedulerConfiguration().prefillChunk
    ) throws {
        let file = try GGUFFile(path: path)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let config = weights.config
        let preset = requested ?? ChatPreset.infer(architecture: config.architecture)
        let limit = backend == .metal ? min(config.contextLength, StepEncoder.maximumContext) : config.contextLength
        let capacity = contextLength ?? limit
        guard capacity >= 1 else { throw GenerateError.invalidContext(capacity) }
        let slots = requestedSlots ?? Self.defaultSlots(for: backend)
        guard slots >= 1 else { throw EngineHostError.invalidSlots(slots) }
        let budget = requestedBudget ?? max(SchedulerConfiguration().maxBatchTokens, slots)
        let model: any BatchDecoderBackend
        switch backend {
        case .cpu: model = try CPUBatchModel(weights: weights, capacity: capacity, slots: slots, maxBatchSize: budget)
        case .metal: model = try MetalModel(weights: weights, capacity: capacity, slots: slots, maxBatch: budget)
        }
        let name = URL(fileURLWithPath: path).lastPathComponent
        let derivedName = name.hasSuffix(".gguf") ? String(name.dropLast(5)) : name
        let created = (try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date)
            .map { Int($0.timeIntervalSince1970) } ?? Int(Date().timeIntervalSince1970)
        try self.init(
            backend: model, tokenizer: tokenizer, preset: preset,
            configuration: SchedulerConfiguration(maxBatchTokens: budget, prefillChunk: prefillChunk),
            info: EngineInfo(modelName: requestedName ?? derivedName, architecture: config.architecture, created: created,
                             backend: backend.rawValue, model: model),
            defaultMaxTokens: defaultMaxTokens)
    }

    /// The thread ends, and the model with it, before this returns.
    deinit { loop.stop() }

    /// What the engine has done: forward passes, tokens, and the most sequences that shared one.
    public var statistics: EngineStatistics { loop.statistics }

    /// Renders `messages` with the preset and runs one generation. `onText` sees each decoded text piece and returns false to stop (a
    /// disconnect or a stop string); its error, if any, is rethrown after the generation ends.
    public func generate(
        messages: [ChatMessage], maxNewTokens: Int, sampling: SamplingParams,
        onText: (String) throws -> Bool
    ) throws -> GenerationResult {
        let prompt = try preset.prompt(messages, tokenizer: tokenizer)
        return try generate(promptTokens: prompt, maxNewTokens: maxNewTokens, sampling: sampling, onText: onText)
    }

    /// The same for a prompt that is already tokens. The calling thread waits for its request, which runs beside the others that the
    /// engine has; `onText` runs on this thread, so a slow reader slows its own request's delivery and nothing else.
    public func generate(
        promptTokens prompt: [Int], maxNewTokens: Int, sampling: SamplingParams,
        onText: (String) throws -> Bool
    ) throws -> GenerationResult {
        guard !prompt.isEmpty else { throw EngineHostError.emptyPrompt }
        guard prompt.count <= capacity else { throw EngineHostError.contextExceeded(prompt: prompt.count, capacity: capacity) }
        let limit = max(0, min(maxNewTokens, capacity - prompt.count))
        let ticket = loop.submit(GenerationRequest(promptTokens: prompt, maxNewTokens: limit, sampling: sampling, usesCache: true))

        // Hand every piece to `onText`, in order, until it says stop or fails. The engine may be ahead: pieces that arrive after the
        // stop are dropped, and the request is asked to end.
        var consumed = 0
        var stopped = false
        var writeError: (any Error)?
        var outcome: Result<GenerationResult, any Error>
        while true {
            let (pieces, ended) = ticket.collect()
            for piece in pieces where !stopped {
                consumed += 1
                do { stopped = try !onText(piece.text) } catch { writeError = error; stopped = true }
                if stopped { loop.cancel(ticket) }
            }
            if let ended { outcome = ended; break }
        }
        if let writeError { throw writeError }
        let result = try outcome.get()
        return stopped ? try cut(result, after: consumed) : result
    }

    /// For a request that needs the rendered prompt (tests and the token count before generation).
    public func promptTokens(messages: [ChatMessage]) throws -> [Int] {
        try preset.prompt(messages, tokenizer: tokenizer)
    }

    /// The result the session would have given if it had stopped where the reader did: after `count` tokens, cancelled. The engine runs
    /// ahead of its reader, so its own result may hold more tokens than the reader saw (and a different end). The text is decoded again
    /// from the tokens that were kept, so `text` is exactly the pieces the reader saw and `trailingText` what the decoder still held.
    private func cut(_ result: GenerationResult, after count: Int) throws -> GenerationResult {
        let kept = Array(result.tokens.prefix(count))
        var decoder = tokenizer.makeStreamingDecoder(renderSpecial: false)
        var text = ""
        for token in kept { text += try decoder.append(token) }
        let trailing = decoder.finish()
        return GenerationResult(
            finishReason: .cancelled, promptTokens: result.promptTokens, cachedTokens: result.cachedTokens, tokens: kept,
            text: text + trailing, trailingText: trailing, prefillSeconds: result.prefillSeconds, decodeSeconds: result.decodeSeconds,
            decodeSteps: min(result.decodeSteps, max(0, count - 1)))
    }
}
