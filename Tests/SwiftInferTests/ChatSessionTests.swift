// M6 tests, part 2: a two-turn chat, prefix reuse, and the REPL (plan 7.9 and 7.10, M6's exit criterion).
//
// The chat can only be tested on a model whose vocabulary has the preset's control tokens, so these tests use SmolLM2 and skip
// with a visible message when the file is not there. The second turn is the point: its report must show that the first turn's
// prompt and the reply were reused and only the new tokens were prefilled, and a cold run of the same conversation must select
// the same tokens.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M6 · chat, prefix reuse and the transcript")
struct ChatSessionTests {
    private static func smollm2() throws -> (GGUFFile, ModelWeights, Tokenizer) {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let file = try GGUFFile(path: url.path)
        return (file, try ModelWeights(file: file), try Tokenizer(file: file))
    }

    @Test("a two-turn chat reuses the first turn's prefix, prefills only the new tokens, and appends the reply",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func twoTurnTranscript() throws {
        let (_, weights, tokenizer) = try Self.smollm2()
        var chat = try ChatConversation(
            backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer, preset: .smollm2)
        let first = try chat.respond(to: "Name a primary color.", maxNewTokens: 6)
        #expect(first.cachedTokens == 0 && first.prefilledTokens == first.promptTokens)
        // One token is enough for the comparison below; a longer reply would make the cold run (which recomputes the whole
        // prefix at every step) the slowest test in the suite.
        let second = try chat.respond(to: "And another?", maxNewTokens: 1)
        #expect(second.cachedTokens > 0, "the second turn must reuse the first turn's prompt and reply")
        #expect(second.prefilledTokens < second.promptTokens)
        #expect(second.promptTokens > first.promptTokens)
        #expect(chat.messages.count == 4)
        #expect(chat.messages.map(\.role) == [.user, .assistant, .user, .assistant])
        #expect(chat.messages[1].content == first.reply && chat.messages[3].content == second.reply)

        // The second turn's prompt, prefilled warm and cold: the logits agree bit for bit, and the cold generation selects the
        // same token. (The chat already ran the prompt; `prefill` reuses it, so only its last token runs again.)
        let prompt = try ChatPreset.smollm2.prompt(Array(chat.messages.dropLast()), tokenizer: tokenizer)
        let warmPrefill = try chat.prefill(prompt)
        var coldPrefillSession = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer)
        let coldPrefill = try coldPrefillSession.prefill(prompt, reuseCache: false)
        #expect(warmPrefill.reused == prompt.count - 1)
        #expect(warmPrefill.logits == coldPrefill.logits)
        var cold = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer)
        let coldResult = try cold.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 1, usesCache: false))
        #expect(coldResult.tokens == second.result.tokens, "the cache changes the cost, not the answer")
        #expect(coldResult.text == second.reply)

        try chat.reset()
        #expect(chat.messages.isEmpty && chat.session.cachedTokenIDs.isEmpty)
    }

    @Test("the REPL writes the replies to emit, reports one line per turn, and quits on /exit",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func replTranscript() throws {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let lines = ["Name a primary color.", "And another?", "/exit"]
        var index = 0
        var emitted = ""
        var reports: [String] = []
        var options = ChatOptions()
        options.backend = .cpu
        options.contextLength = 256
        options.maxTokens = 6
        let entries = try runChat(
            path: url.path, options: options,
            readLine: {
                guard index < lines.count else { return nil }
                defer { index += 1 }
                return lines[index]
            },
            emit: { emitted += $0 }, report: { reports.append($0) })
        #expect(entries.count == 2)
        #expect(entries[1].cachedTokens > 0 && entries[1].prefilledTokens < entries[1].promptTokens)
        #expect(emitted.contains(entries[0].reply) && emitted.contains(entries[1].reply))
        #expect(reports.contains { $0.contains("reused") && $0.contains("prefilled") })
        #expect(reports.last == "chat          2 turns")
    }
}
