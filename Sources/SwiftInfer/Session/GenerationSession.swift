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
// Prefix reuse (`cachedTokens`) arrives with M6: every call here starts from an empty cache.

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

    public init(promptTokens: [Int], maxNewTokens: Int, sampling: SamplingParams = .greedy, renderSpecial: Bool = false) {
        self.promptTokens = promptTokens
        self.maxNewTokens = maxNewTokens
        self.sampling = sampling
        self.renderSpecial = renderSpecial
    }
}

public struct GenerationResult: Equatable, Sendable {
    public let finishReason: FinishReason
    public let promptTokens: Int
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
        try backend.truncateCache(to: 0)

        // Prefill: the whole prompt, one token at a time. Only the last logits matter.
        let clock = ContinuousClock()
        let prefillStart = clock.now
        var logits: [Float] = []
        for (position, token) in request.promptTokens.enumerated() {
            logits = try backend.step(token: token, position: position)
        }
        let prefillSeconds = Self.seconds(prefillStart.duration(to: clock.now))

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
            logits = try backend.step(token: token, position: backend.cachedLength)
            decodeSteps += 1
        }
        let trailing = decoder.finish()
        text += trailing

        return GenerationResult(
            finishReason: finish, promptTokens: request.promptTokens.count, tokens: tokens, text: text, trailingText: trailing,
            prefillSeconds: prefillSeconds, decodeSeconds: Self.seconds(decodeStart.duration(to: clock.now)), decodeSteps: decodeSteps)
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}
