// M6 tests, part 1: the chat presets against the models' own Jinja templates (plan 7.3, verification layer 3b).
//
// The engine has no Jinja (D-4). The prompts are hard-coded rules, so they can be wrong in a way that looks plausible. The
// golden file (Fixtures/chat-goldens.json) is the answer: three conversations per model, rendered with jinja2 3.1.6 with
// `trim_blocks` and `lstrip_blocks` from the `tokenizer.chat_template` in the GGUF file, and tokenized with llama-tokenize.
// This suite needs neither Python nor llama.cpp; it reads the committed file.

import Foundation
import Testing
@testable import SwiftInfer

struct ChatGoldens: Decodable {
    struct Message: Decodable, Equatable {
        let role: String
        let content: String
    }

    struct Conversation: Decodable {
        let name: String
        let messages: [Message]
        let prompt: String
        let ids: [Int]?
    }

    struct Model: Decodable {
        let file: String
        let preset: String
        let templateSHA256: String
        let bosToken: String
        let eosToken: String
        let conversations: [Conversation]

        enum CodingKeys: String, CodingKey {
            case file, preset, conversations
            case bosToken = "bos_token"
            case eosToken = "eos_token"
            case templateSHA256 = "template_sha256"
        }
    }

    let generator: String
    let jinja2: String
    let models: [String: Model]

    /// Tests/SwiftInferTests/Fixtures/chat-goldens.json, found from this file's own path.
    static var url: URL {
        var url = URL(fileURLWithPath: #filePath)
        url.deleteLastPathComponent()
        return url.appendingPathComponent("Fixtures").appendingPathComponent("chat-goldens.json")
    }

    static func load() throws -> ChatGoldens {
        try JSONDecoder().decode(ChatGoldens.self, from: Data(contentsOf: url))
    }
}

@Suite("M6 · chat presets against the models' Jinja templates")
struct ChatPresetTests {
    private static let presets: [(key: String, preset: ChatPreset, model: PinnedModel)] = [
        ("smollm2", .smollm2, .smolLM2Q8),
        ("olmoe", .olmoe, .olmoeQ8),
    ]

    private func messages(_ conversation: ChatGoldens.Conversation) -> [ChatMessage] {
        conversation.messages.map { ChatMessage(role: ChatRole(rawValue: $0.role)!, content: $0.content) }
    }

    // MARK: The golden prompts

    @Test("the hard-coded preset renders byte the model's own Jinja template renders, for three conversations per model")
    func renderedPromptsMatchJinja() throws {
        let goldens = try ChatGoldens.load()
        #expect(goldens.jinja2.hasPrefix("3."), "the file records the Jinja version it was made with")
        for entry in Self.presets {
            let model = try #require(goldens.models[entry.key])
            #expect(model.preset == entry.preset.rawValue)
            #expect(model.conversations.count == 3)
            for conversation in model.conversations {
                let rendered = try entry.preset.text(messages(conversation))
                #expect(rendered == conversation.prompt, "\(entry.key), \(conversation.name): \(rendered.debugDescription)")
                // A control token is never spelled into a text segment: it is inserted by ID (C14). Only the tokens the
                // vocabulary marks as control count; OLMoE's <|user|> is ordinary text there.
                let control = entry.preset == .smollm2 ? ["<|im_start|>", "<|im_end|>"] : ["<|endoftext|>"]
                for segment in try entry.preset.render(messages(conversation)) {
                    if case .text(let text) = segment {
                        for token in control {
                            #expect(!text.contains(token), "\(entry.key), \(conversation.name): control token text in \(text.debugDescription)")
                        }
                    }
                }
            }
        }
    }

    @Test("the preset prompts tokenize to llama-tokenize's IDs, not merely to the same text",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2TokenIDs() throws { try checkTokenIDs(for: "smollm2", preset: .smollm2, model: .smolLM2Q8) }

    @Test("the OLMoE preset prompts tokenize to llama-tokenize's IDs",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeTokenIDs() throws { try checkTokenIDs(for: "olmoe", preset: .olmoe, model: .olmoeQ8) }

    private func checkTokenIDs(for key: String, preset: ChatPreset, model: PinnedModel) throws {
        let goldens = try ChatGoldens.load()
        let golden = try #require(goldens.models[key])
        let file = try GGUFFile(path: try #require(ModelFiles.url(for: model)).path)
        let tokenizer = try Tokenizer(file: file)
        for conversation in golden.conversations {
            let expected = conversation.ids
            #expect(expected != nil, "the golden file should carry IDs; regenerate it with llama-tokenize installed")
            guard let expected else { continue }
            let actual = try preset.prompt(messages(conversation), tokenizer: tokenizer)
            #expect(actual == expected, "\(key), \(conversation.name)")
        }
    }

    // MARK: The rules, by hand

    @Test("SmolLM2 inserts its default system message only when the first message is not a system message")
    func smollm2DefaultSystem() throws {
        let user = ChatMessage(role: .user, content: "hi")
        let text = try ChatPreset.smollm2.text([user])
        #expect(text.hasPrefix("<|im_start|>system\n" + ChatPreset.smollm2SystemMessage + "<|im_end|>\n"))
        let withSystem = try ChatPreset.smollm2.text([ChatMessage(role: .system, content: "be brief"), user])
        #expect(withSystem.hasPrefix("<|im_start|>system\nbe brief<|im_end|>\n"))
        #expect(!withSystem.contains(ChatPreset.smollm2SystemMessage))
        // OLMoE has no default system message.
        #expect(try ChatPreset.olmoe.text([user]) == "<|endoftext|><|user|>\nhi\n<|assistant|>\n")
    }

    @Test("an assistant turn ends with the end-of-sequence token in OLMoE, and each preset's opening and closing tokens are exact")
    func roleRules() throws {
        let messages = [
            ChatMessage(role: .user, content: "Hello"),
            ChatMessage(role: .assistant, content: "Hi."),
            ChatMessage(role: .user, content: "Again"),
        ]
        let olmoe = try ChatPreset.olmoe.text(messages)
        #expect(olmoe == "<|endoftext|><|user|>\nHello\n<|assistant|>\nHi.<|endoftext|>\n<|user|>\nAgain\n<|assistant|>\n")
        let smollm2 = try ChatPreset.smollm2.text(messages)
        #expect(smollm2.hasSuffix("<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n"))
        #expect(try ChatPreset.olmoe.text(messages, addGenerationPrompt: false).hasSuffix("Again\n"))
        #expect(try ChatPreset.smollm2.text(messages, addGenerationPrompt: false).hasSuffix("Again<|im_end|>\n"))
    }

    @Test("the preset follows the architecture, and an empty conversation or a missing control token is a typed error")
    func presetRules() throws {
        #expect(ChatPreset.infer(architecture: "olmoe") == .olmoe)
        #expect(ChatPreset.infer(architecture: "llama") == .smollm2)
        #expect(throws: ChatTemplateError.emptyConversation(preset: .smollm2)) { try ChatPreset.smollm2.text([]) }
        #expect(throws: ChatTemplateError.emptyConversation(preset: .olmoe)) { try ChatPreset.olmoe.text([]) }
        // The course's toy vocabulary has no ChatML tokens: rendering works, tokenizing names the missing token.
        let toy = try ToyTokenizer.tokenizer()
        #expect(throws: ChatTemplateError.unknownSpecialToken("<|im_start|>", preset: .smollm2)) {
            try ChatPreset.smollm2.prompt([ChatMessage(role: .user, content: "hi")], tokenizer: toy)
        }
    }
}
