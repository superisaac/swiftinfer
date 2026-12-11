// EngineHost: the one shared piece of mutable state behind the server (plan D13, R9 and 7.11).
//
// A connection thread parses, validates, renders and tokenizes without touching the engine. Only the generation takes this
// host's lock, so one request reaches the KV cache at a time, whatever the number of connections. The backend is an enum of the
// two supported models because `DecoderBackend` is generic and the server does not care which one runs.

import Foundation

public enum LoadedModel: DecoderBackend {
    case cpu(CPUModel)
    case metal(MetalModel)

    public var vocabularySize: Int {
        switch self { case .cpu(let model): return model.vocabularySize; case .metal(let model): return model.vocabularySize }
    }
    public var capacity: Int {
        switch self { case .cpu(let model): return model.capacity; case .metal(let model): return model.capacity }
    }
    public var cachedLength: Int {
        switch self { case .cpu(let model): return model.cachedLength; case .metal(let model): return model.cachedLength }
    }
    public mutating func step(token: Int, position: Int) throws -> [Float] {
        switch self {
        case .cpu(var model): let logits = try model.step(token: token, position: position); self = .cpu(model); return logits
        case .metal(let model): return try model.step(token: token, position: position)
        }
    }
    public mutating func truncateCache(to length: Int) throws {
        switch self {
        case .cpu(var model): try model.truncateCache(to: length); self = .cpu(model)
        case .metal(let model): try model.truncateCache(to: length)
        }
    }
}

public struct EngineInfo: Sendable {
    public let modelName: String
    public let architecture: String
    public let contextLength: Int
    public let created: Int
    public let backend: String
}

public enum EngineHostError: Error, Equatable, CustomStringConvertible {
    case contextExceeded(prompt: Int, capacity: Int)
    case emptyPrompt

    public var description: String {
        switch self {
        case .contextExceeded(let prompt, let capacity):
            return "the prompt has \(prompt) tokens but the context holds \(capacity)"
        case .emptyPrompt: return "the conversation is empty"
        }
    }
}

public final class EngineHost: @unchecked Sendable {
    public let tokenizer: Tokenizer
    public let preset: ChatPreset
    public let info: EngineInfo
    public let defaultMaxTokens: Int
    private let lock = NSLock()
    private var session: GenerationSession<LoadedModel>

    public init(
        path: String, backend: BackendKind, contextLength: Int?, preset requested: ChatPreset?,
        modelName requestedName: String? = nil, defaultMaxTokens: Int = 512
    ) throws {
        let file = try GGUFFile(path: path)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let config = weights.config
        let preset = requested ?? ChatPreset.infer(architecture: config.architecture)
        let limit = backend == .metal ? min(config.contextLength, StepEncoder.maximumContext) : config.contextLength
        let capacity = contextLength ?? limit
        guard capacity >= 1 else { throw GenerateError.invalidContext(capacity) }
        let model: LoadedModel
        switch backend {
        case .cpu: model = .cpu(try CPUModel(weights: weights, capacity: capacity))
        case .metal: model = .metal(try MetalModel(weights: weights, capacity: capacity))
        }
        session = try GenerationSession(backend: model, tokenizer: tokenizer)
        self.tokenizer = tokenizer
        self.preset = preset
        self.defaultMaxTokens = defaultMaxTokens
        let name = URL(fileURLWithPath: path).lastPathComponent
        let derivedName = name.hasSuffix(".gguf") ? String(name.dropLast(5)) : name
        let modelName = requestedName ?? derivedName
        let created = (try? FileManager.default.attributesOfItem(atPath: path)[.modificationDate] as? Date)
            .map { Int($0.timeIntervalSince1970) } ?? Int(Date().timeIntervalSince1970)
        info = EngineInfo(modelName: modelName, architecture: config.architecture, contextLength: capacity,
                          created: created, backend: backend.rawValue)
    }

    /// Renders `messages` with the preset and runs one generation under the lock. `onText` sees each decoded text piece and
    /// returns false to stop (a disconnect or a stop string); its error, if any, is rethrown after the generation ends.
    public func generate(
        messages: [ChatMessage], maxNewTokens: Int, sampling: SamplingParams,
        onText: (String) throws -> Bool
    ) throws -> GenerationResult {
        let prompt = try preset.prompt(messages, tokenizer: tokenizer)
        guard !prompt.isEmpty else { throw EngineHostError.emptyPrompt }
        lock.lock()
        defer { lock.unlock() }
        guard prompt.count <= session.backend.capacity else {
            throw EngineHostError.contextExceeded(prompt: prompt.count, capacity: session.backend.capacity)
        }
        let limit = max(0, min(maxNewTokens, session.backend.capacity - prompt.count))
        var writeError: Error?
        let result = try session.generate(
            GenerationRequest(promptTokens: prompt, maxNewTokens: limit, sampling: sampling, usesCache: true)
        ) { _, text in
            do { return try onText(text) } catch { writeError = error; return false }
        }
        if let writeError { throw writeError }
        return result
    }

    /// For a request that needs the rendered prompt (tests and the token count before generation).
    public func promptTokens(messages: [ChatMessage]) throws -> [Int] {
        try preset.prompt(messages, tokenizer: tokenizer)
    }
}
