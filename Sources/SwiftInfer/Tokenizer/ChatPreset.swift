// ChatPreset: a conversation as a list of messages, rendered into the prompt a chat model expects.
//
// Course: none (the course has no chat template); plan section 7.3 and decision D-4. The rules are the models' own Jinja
// templates from `tokenizer.chat_template` in their GGUF files, transcribed by hand: this engine has no Jinja, on purpose.
// M6 renders the same three conversations per model with a real Jinja engine (`scripts/gen-chat-goldens.py`, dev-only) and
// commits the result, so a transcription mistake is a test failure and not a plausible-looking prompt (verification layer 3b).
//
// Two things the rules decide, and one that the tokenizer decides:
//   - control tokens are inserted by ID (`ChatSegment.special`), never spelled into the text. `parseSpecial: false` does not
//     switch off user-defined tokens in llama.cpp, so writing `<|im_end|>` as text would be ambiguous (C14).
//   - the text between them is tokenized with `parseSpecial: false`, so a message that mentions `<|im_start|>` stays text.
//   - `addGenerationPrompt` ends with the token that opens the assistant's turn, so the model continues the reply.
//
// SmolLM2 (ChatML): each message is `<|im_start|>{role}\n{content}<|im_end|>\n`, and if the first message is not a system
// message the default one is inserted. The generation prompt is `<|im_start|>assistant\n`.
//
// OLMoE: starts with `<|endoftext|>`; a system or user message is `<|system|>\n{content}\n` or `<|user|>\n{content}\n`, an
// assistant message is `<|assistant|>\n{content}<|endoftext|>\n`; the generation prompt is `<|assistant|>\n`. There is no
// default system message. Only `<|endoftext|>` is a control token in that vocabulary: `<|system|>`, `<|user|>` and
// `<|assistant|>` are ordinary text there (checked in the GGUF's token types), so they are written as text and tokenized by the
// normal rules. SmolLM2's `<|im_start|>` and `<|im_end|>` are control tokens and are inserted by ID.
//
// The newlines came out of the templates as Jinja's `trim_blocks` and `lstrip_blocks` render them, which is what the golden
// test pins; the plan's derivation by hand agreed with all six prompts (three conversations per model).

public enum ChatRole: String, CaseIterable, Sendable {
    case system
    case user
    case assistant
}

public struct ChatMessage: Equatable, Sendable {
    public let role: ChatRole
    public let content: String

    public init(role: ChatRole, content: String) {
        self.role = role
        self.content = content
    }

    /// For wire formats that carry the role as a string (the server of M11). nil when the role is not one of the three.
    public init?(role: String, content: String) {
        guard let role = ChatRole(rawValue: role) else { return nil }
        self.init(role: role, content: content)
    }
}

/// One piece of a rendered prompt: a control token to insert by ID, or text to tokenize.
public enum ChatSegment: Equatable, Sendable {
    case special(String)
    case text(String)

    public var string: String {
        switch self {
        case .special(let text), .text(let text): return text
        }
    }
}

public enum ChatTemplateError: Error, Equatable, CustomStringConvertible {
    case emptyConversation(preset: ChatPreset)
    case unknownSpecialToken(String, preset: ChatPreset)

    public var description: String {
        switch self {
        case .emptyConversation(let preset):
            return "the \(preset.rawValue) conversation has no messages, so there is nothing to render"
        case .unknownSpecialToken(let text, let preset):
            return "the \(preset.rawValue) preset needs the control token \(printable(text)), which this model's vocabulary does not have"
        }
    }
}

public enum ChatPreset: String, CaseIterable, Sendable {
    case smollm2
    case olmoe

    /// The default system message SmolLM2's template inserts when the conversation does not begin with one.
    public static let smollm2SystemMessage = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

    /// The preset a model uses, from the architecture the file declares. Both supported architectures have one model family here;
    /// `--preset` overrides this for a file whose template differs.
    public static func infer(architecture: String) -> ChatPreset {
        architecture == "olmoe" ? .olmoe : .smollm2
    }

    public var description: String {
        switch self {
        case .smollm2: return "smollm2 (ChatML: <|im_start|>role, content, <|im_end|>)"
        case .olmoe: return "olmoe (<|endoftext|>, <|role|> lines, <|endoftext|> after an assistant turn)"
        }
    }

    /// The prompt as segments. Control tokens are named, not spelled; `prompt(_:tokenizer:)` turns them into IDs.
    public func render(_ messages: [ChatMessage], addGenerationPrompt: Bool = true) throws -> [ChatSegment] {
        guard !messages.isEmpty else { throw ChatTemplateError.emptyConversation(preset: self) }
        var segments: [ChatSegment] = []
        switch self {
        case .smollm2:
            var conversation = messages
            if conversation[0].role != .system {
                conversation.insert(ChatMessage(role: .system, content: Self.smollm2SystemMessage), at: 0)
            }
            for message in conversation {
                segments.append(.special("<|im_start|>"))
                segments.append(.text(message.role.rawValue + "\n" + message.content))
                segments.append(.special("<|im_end|>"))
                segments.append(.text("\n"))
            }
            if addGenerationPrompt {
                segments.append(.special("<|im_start|>"))
                segments.append(.text("assistant\n"))
            }
        case .olmoe:
            segments.append(.special("<|endoftext|>"))
            for message in messages {
                segments.append(.text("<|" + message.role.rawValue + "|>\n" + message.content))
                if message.role == .assistant {
                    segments.append(.special("<|endoftext|>"))
                }
                segments.append(.text("\n"))
            }
            if addGenerationPrompt {
                segments.append(.text("<|assistant|>\n"))
            }
        }
        return segments
    }

    /// The rendered prompt as a string. Equal to what the model's own Jinja template produces with `trim_blocks` and
    /// `lstrip_blocks`, which the golden test checks (3 conversations per model).
    public func text(_ messages: [ChatMessage], addGenerationPrompt: Bool = true) throws -> String {
        try render(messages, addGenerationPrompt: addGenerationPrompt).map(\.string).joined()
    }

    /// The prompt's token IDs: control tokens by ID, everything else with `parseSpecial: false` (C14).
    public func prompt(_ messages: [ChatMessage], tokenizer: Tokenizer, addGenerationPrompt: Bool = true) throws -> [Int] {
        var ids: [Int] = []
        for segment in try render(messages, addGenerationPrompt: addGenerationPrompt) {
            switch segment {
            case .special(let text):
                guard let id = tokenizer.vocabulary.id(forText: text) else {
                    throw ChatTemplateError.unknownSpecialToken(text, preset: self)
                }
                ids.append(id)
            case .text(let text):
                ids += try tokenizer.encode(text, addSpecial: false, parseSpecial: false)
            }
        }
        return ids
    }
}
