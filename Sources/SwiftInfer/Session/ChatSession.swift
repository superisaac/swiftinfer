// ChatConversation: a chat with one model, as a list of messages that is re-rendered on every turn.
//
// Course: none for chat; plan sections 7.3 (presets) and 7.9 (the session and prefix reuse), decision D-4 (hard-coded presets).
//
// Every turn appends the user's message, renders the whole conversation with the model's preset, and runs it through the same
// GenerationSession as `generate`. The previous turn's prompt, the assistant's reply and the start of the new turn share a token
// prefix with the new prompt, so prefix reuse (M6) prefills only what follows it: that is why the reply is added to the message
// list as *text*. Re-tokenizing that text may not reproduce the exact token IDs that were generated (a different merge path can
// end at the same bytes), which only makes the common prefix shorter (plan 7.9). The counters of each turn show the effect.
//
// M14 adds two things the interactive REPL needs and the buffered `chat` command ignores: an optional system message kept
// across `/clear`, and a streaming callback that sees each token's text as the session produces it.

public struct ChatTurn: Sendable {
    /// The text the model produced this turn.
    public let reply: String
    /// Prompt tokens of the rendered conversation, and how many of them were already cached.
    public let promptTokens: Int
    public let cachedTokens: Int
    /// How many tokens this turn actually prefilled: `promptTokens - cachedTokens`.
    public var prefilledTokens: Int { promptTokens - cachedTokens }
    public let result: GenerationResult
}

public struct ChatConversation<Backend: DecoderBackend> {
    public private(set) var session: GenerationSession<Backend>
    public let preset: ChatPreset
    /// The system message the conversation starts with, if one was configured; `/clear` keeps it.
    public let systemMessage: String?
    public private(set) var messages: [ChatMessage] = []

    public init(backend: Backend, tokenizer: Tokenizer, preset: ChatPreset, system: String? = nil) throws {
        session = try GenerationSession(backend: backend, tokenizer: tokenizer)
        self.preset = preset
        systemMessage = system
        if let system { messages.append(ChatMessage(role: .system, content: system)) }
    }

    /// Appends the user's message, renders the conversation, generates the reply, and appends the reply as an assistant
    /// message. `onText` sees each token's text as it is produced (empty while a character is unfinished) and returns whether
    /// to continue; the default accepts every token and buffers the reply, as `chat` does. A failed generation still leaves
    /// the user's message in the list; the caller decides whether to reset.
    public mutating func respond(
        to text: String, maxNewTokens: Int, sampling: SamplingParams = .greedy, usesCache: Bool = true,
        onText: (String) -> Bool = { _ in true }
    ) throws -> ChatTurn {
        messages.append(ChatMessage(role: .user, content: text))
        let prompt = try preset.prompt(messages, tokenizer: session.tokenizer)
        let request = GenerationRequest(
            promptTokens: prompt, maxNewTokens: maxNewTokens, sampling: sampling, usesCache: usesCache)
        let result = try session.generate(request) { _, piece in onText(piece) }
        messages.append(ChatMessage(role: .assistant, content: result.text))
        return ChatTurn(
            reply: result.text, promptTokens: prompt.count, cachedTokens: result.cachedTokens, result: result)
    }

    /// Runs the session's prefill for an already rendered prompt; the warm-against-cold logits test of plan 7.9 uses it.
    public mutating func prefill(_ prompt: [Int], reuseCache: Bool = true) throws -> GenerationSession<Backend>.PrefillOutcome {
        try session.prefill(prompt, reuseCache: reuseCache)
    }

    /// Forgets the conversation and the cache. A configured system message stays at the start of the conversation.
    public mutating func reset() throws {
        messages.removeAll()
        if let systemMessage { messages.append(ChatMessage(role: .system, content: systemMessage)) }
        try session.resetCache()
    }
}
