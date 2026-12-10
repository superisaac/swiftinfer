// GenerationSession: the loop that turns a prompt into text. It owns nothing the backends differ in, so the same loop drives
// the CPU model, the Metal model, `generate`, `chat` and, from M11, the server.
//
// Course: P039 (prefill), P040 (autoregressive decode), P038 (sampling), P037 (streaming detokenization), P044 (report prefill
// and decode separately). Plan section 7.9.
//
//     prefill   run every prompt token through the backend, one at a time (plan D6); the cache fills as a side effect, and
//               only the logits of the last prompt token are used
//     decode    sample a token from the latest logits; stop on EOS, on the token limit, or on a full cache; otherwise feed the
//               token back through the backend at the next position and repeat
//
// The token that is sampled last is never run through the model (its logits would be unused), so the cache holds the prompt and
// all generated tokens but the last. The end-of-sequence token is not part of the output: it is neither delivered nor counted.
// (llama.cpp ends generation on a longer list of "end of generation" tokens; this build uses the model's EOS token only.)
//
// Contract, shared by every caller (plan 7.9): a request is `(promptTokens, maxNewTokens, SamplingParams)`; a callback sees each
// generated token with the text it completes and returns false to stop; the result carries a `FinishReason` and the counts.
//
// Prefix reuse (M6, plan 7.9): the session remembers the token IDs whose keys and values are in the backend's cache. A new
// prompt keeps the longest common prefix but never all of it (the last prompt token is always run again, so its logits exist),
// and only the tokens after that prefix are prefilled. The rules are token IDs, not text: a rendered assistant turn may
// tokenize differently from what was generated, which shortens the common prefix and never makes it wrong.
//
// The ablation (M6): `usesCache = false` recomputes the whole prefix for every generated token, from an empty cache, which is
// the O(T²) side of the comparison in the guide.

import Foundation

public enum FinishReason: String, Equatable, Sendable {
    /// The model produced its end-of-sequence token.
    case eos
    /// `maxNewTokens` tokens were generated.
    case length
    /// The cache is full, so the last token could not be fed back.
    case contextFull
    /// The callback returned false.
    case cancelled
}

public enum SessionError: Error, Equatable, CustomStringConvertible {
    case emptyPrompt
    case promptTooLong(tokens: Int, capacity: Int)
    case invalidMaxTokens(Int)

    public var description: String {
        switch self {
        case .emptyPrompt:
            return "the prompt has no tokens, so the model has nothing to continue from"
        case .promptTooLong(let tokens, let capacity):
            return "the prompt has \(tokens) tokens, but the context holds \(capacity); raise --ctx"
        case .invalidMaxTokens(let value):
            return "the token limit \(value) is invalid: it must be 0 or more"
        }
    }
}

public struct GenerationRequest: Sendable {
    public var promptTokens: [Int]
    public var maxNewTokens: Int
    public var sampling: SamplingParams
    /// Write the texts of control tokens (such as `<|im_end|>`) into the output. Off by default, as in llama.cpp.
    public var renderSpecial: Bool
    /// Reuse the pinned token IDs of the previous request and recompute only what follows them (M6). False is the ablation:
    /// every generated token reruns the whole prefix.
    public var usesCache: Bool

    public init(
        promptTokens: [Int], maxNewTokens: Int, sampling: SamplingParams = .greedy, renderSpecial: Bool = false,
        usesCache: Bool = true
    ) {
        self.promptTokens = promptTokens
        self.maxNewTokens = maxNewTokens
        self.sampling = sampling
        self.renderSpecial = renderSpecial
        self.usesCache = usesCache
    }
}

public struct GenerationResult: Equatable, Sendable {
    public let finishReason: FinishReason
    public let promptTokens: Int
    /// Prompt tokens whose keys and values were already in the cache and were not run again: the prefix reused (plan 7.9).
    public let cachedTokens: Int
    /// The generated tokens, in order. The EOS token that ends a generation is not among them.
    public let tokens: [Int]
    public var completionTokens: Int { tokens.count }
    /// All generated text: the pieces the callback saw, then `trailingText`.
    public let text: String
    /// What the streaming decoder still held back when generation stopped (an unfinished character becomes U+FFFD).
    /// A streaming caller prints it after the last callback; `text` already includes it.
    public let trailingText: String
    /// Seconds spent running the prompt through the model: the time to the first token, less one sampling step.
    public let prefillSeconds: Double
    /// Seconds spent in the decode loop after the prefill, sampling and text decoding included.
    public let decodeSeconds: Double
    /// How many tokens were run through the model in the decode loop (one fewer than were generated: the last is not fed back).
    public let decodeSteps: Int
}

public struct GenerationSession<Backend: DecoderBackend> {
    public private(set) var backend: Backend
    public let tokenizer: Tokenizer
    /// The token IDs whose keys and values the backend's cache holds, in order. The cache's length is this count after every
    /// completed step; a failed step leaves both unchanged.
    public private(set) var cachedTokenIDs: [Int] = []

    /// A backend and a tokenizer must agree on the vocabulary: a logit with no token, or a token with no logit, is a wrong model.
    public init(backend: Backend, tokenizer: Tokenizer) throws {
        guard tokenizer.vocabulary.count == backend.vocabularySize else {
            throw ModelError.vocabularyMismatch(tokenizer: tokenizer.vocabulary.count, embedding: backend.vocabularySize)
        }
        self.backend = backend
        self.tokenizer = tokenizer
    }

    /// Runs one generation. `onToken` is called for every generated token with the text that token completed (empty while a
    /// character is unfinished) and returns whether to go on.
    public mutating func generate(
        _ request: GenerationRequest, onToken: (_ token: Int, _ text: String) -> Bool = { _, _ in true }
    ) throws -> GenerationResult {
        guard request.maxNewTokens >= 0 else { throw SessionError.invalidMaxTokens(request.maxNewTokens) }
        guard !request.promptTokens.isEmpty else { throw SessionError.emptyPrompt }
        guard request.promptTokens.count <= backend.capacity else {
            throw SessionError.promptTooLong(tokens: request.promptTokens.count, capacity: backend.capacity)
        }
        var sampler = try Sampler(request.sampling)

        // Prefill: keep the reusable prefix, run the rest, and use only the last token's logits.
        let clock = ContinuousClock()
        let prefillStart = clock.now
        let prefilled = try prefill(request.promptTokens, reuseCache: request.usesCache)
        let prefillSeconds = Self.seconds(prefillStart.duration(to: clock.now))
        var logits = prefilled.logits

        // Decode.
        let decodeStart = clock.now
        var decoder = tokenizer.makeStreamingDecoder(renderSpecial: request.renderSpecial)
        var tokens: [Int] = []
        var text = ""
        var decodeSteps = 0
        var finish = FinishReason.length
        while tokens.count < request.maxNewTokens {
            let token = try sampler.sample(logits)
            if token == tokenizer.vocabulary.eosID { finish = .eos; break }
            tokens.append(token)
            let piece = try decoder.append(token)
            text += piece
            if !onToken(token, piece) { finish = .cancelled; break }
            if tokens.count == request.maxNewTokens { break }                     // finish stays .length
            if backend.cachedLength >= backend.capacity { finish = .contextFull; break }
            if request.usesCache {
                logits = try run(token, at: cachedTokenIDs.count)
            } else {
                logits = try recompute(cachedTokenIDs + [token])
            }
            decodeSteps += 1
        }
        let trailing = decoder.finish()
        text += trailing

        return GenerationResult(
            finishReason: finish, promptTokens: request.promptTokens.count, cachedTokens: prefilled.reused,
            tokens: tokens, text: text, trailingText: trailing,
            prefillSeconds: prefillSeconds, decodeSeconds: Self.seconds(decodeStart.duration(to: clock.now)), decodeSteps: decodeSteps)
    }

    /// What `prefill` did: the logits of the last prompt token, and how many prompt tokens were already cached.
    public struct PrefillOutcome: Sendable {
        public let logits: [Float]
        public let reused: Int
    }

    /// Forgets every cached position. `chat`'s `/reset` uses it; a new session would allocate a new cache instead.
    public mutating func resetCache() throws {
        try backend.truncateCache(to: 0)
        cachedTokenIDs.removeAll()
    }

    /// Runs `tokens` through the model and returns the last token's logits. With `reuseCache`, the longest common prefix of
    /// `cachedTokenIDs` and `tokens` is kept (but never the whole prompt), the backend is cut back to it, and only the rest is
    /// run; without it the cache is emptied first. A test compares the logits of a warm and a cold prefill.
    public mutating func prefill(_ tokens: [Int], reuseCache: Bool = true) throws -> PrefillOutcome {
        guard !tokens.isEmpty else { throw SessionError.emptyPrompt }
        guard tokens.count <= backend.capacity else {
            throw SessionError.promptTooLong(tokens: tokens.count, capacity: backend.capacity)
        }
        // The session's record and the backend must describe the same cache. They can only differ after a failure outside the
        // session's control; cut both back to the shorter one rather than step at the wrong position.
        if backend.cachedLength != cachedTokenIDs.count {
            let keep = min(backend.cachedLength, cachedTokenIDs.count)
            try backend.truncateCache(to: keep)
            cachedTokenIDs.removeSubrange(keep...)
        }
        var reused = 0
        if reuseCache {
            reused = Self.commonPrefixLength(cachedTokenIDs, tokens)
            // Never reuse the whole prompt: the last prompt token must run again so that its logits exist (plan 7.9).
            if reused == tokens.count { reused = max(0, tokens.count - 1) }
            try backend.truncateCache(to: reused)
            cachedTokenIDs.removeSubrange(reused...)
        } else {
            try backend.truncateCache(to: 0)
            cachedTokenIDs.removeAll()
        }
        var logits: [Float] = []
        for (position, token) in tokens.enumerated() where position >= reused {
            logits = try run(token, at: position)
        }
        return PrefillOutcome(logits: logits, reused: reused)
    }

    /// Runs one token and records it. The backend checks the position against its own length; this keeps the session's record
    /// in step, and it is the only place `cachedTokenIDs` grows.
    private mutating func run(_ token: Int, at position: Int) throws -> [Float] {
        let logits = try backend.step(token: token, position: position)
        cachedTokenIDs.append(token)
        return logits
    }

    /// The ablation: empty the cache and run the whole sequence again, one token at a time.
    private mutating func recompute(_ tokens: [Int]) throws -> [Float] {
        try backend.truncateCache(to: 0)
        cachedTokenIDs.removeAll()
        var logits: [Float] = []
        for (position, token) in tokens.enumerated() { logits = try run(token, at: position) }
        return logits
    }

    /// The longest common prefix of two token-ID lists. Bytes are not involved: IDs are compared as integers.
    static func commonPrefixLength(_ first: [Int], _ second: [Int]) -> Int {
        var length = 0
        while length < first.count, length < second.count, first[length] == second[length] { length += 1 }
        return length
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}
