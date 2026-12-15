// M14 tests: the streaming REPL's command parsing, settings, streaming callback and transcript.
//
// The parsing and setting tests need no model. The streaming and transcript tests use SmolLM2 and skip with a visible message
// when the complete file is absent, like the M6 chat tests. They check three things: the callback sees one piece per generated
// token and the pieces concatenate to the buffered reply; the REPL emits those pieces before the turn's report; and slash
// commands, multiline input and prompts behave as documented without leaking anything into the reply text.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M14 · streaming REPL")
struct ReplTests {
    private static let smolLM2Hint = ModelFiles.fullHint(.smolLM2Q8)

    private static func smolLM2() throws -> (GGUFFile, ModelWeights, Tokenizer) {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let file = try GGUFFile(path: url.path)
        return (file, try ModelWeights(file: file), try Tokenizer(file: file))
    }

    // MARK: Commands and settings (no model)

    @Test("slash lines parse into commands; user text and malformed lines are not commands")
    func commandParsing() {
        #expect(parseReplCommand("/bye") == .quit)
        #expect(parseReplCommand("  /exit  ") == .quit)
        #expect(parseReplCommand("/quit") == .quit)
        #expect(parseReplCommand("/clear") == .clear)
        #expect(parseReplCommand("/reset") == .clear)
        #expect(parseReplCommand("/help") == .help)
        #expect(parseReplCommand("/show") == .show)
        #expect(parseReplCommand("/set temp 0.7") == .set(key: "temp", value: "0.7"))
        #expect(parseReplCommand("/SET TOP-K 40") == .set(key: "top-k", value: "40"))
        #expect(parseReplCommand("/set") == .unknown("/set"), "a /set without a value is reported, not applied")
        #expect(parseReplCommand("/nope") == .unknown("/nope"))
    }

    @Test("settings update only when the value is valid, and an invalid one leaves the previous value")
    func settingUpdates() throws {
        var settings = ReplSettings(options: ReplOptions())
        #expect(settings.maxTokens == 256 && settings.sampling == .greedy)

        try applyReplSetting(key: "max-tokens", value: "4", to: &settings)
        try applyReplSetting(key: "temp", value: "0.5", to: &settings)
        try applyReplSetting(key: "top-k", value: "40", to: &settings)
        try applyReplSetting(key: "top-p", value: "0.9", to: &settings)
        try applyReplSetting(key: "seed", value: "7", to: &settings)
        #expect(settings.maxTokens == 4)
        #expect(settings.sampling == SamplingParams(temperature: 0.5, topK: 40, topP: 0.9, seed: 7))

        try applyReplSetting(key: "top-k", value: "0", to: &settings)
        try applyReplSetting(key: "top-p", value: "off", to: &settings)
        #expect(settings.sampling.topK == nil && settings.sampling.topP == nil)

        let before = settings
        #expect(throws: ReplSettingError.self) { try applyReplSetting(key: "max-tokens", value: "-1", to: &settings) }
        #expect(throws: ReplSettingError.self) { try applyReplSetting(key: "seed", value: "-2", to: &settings) }
        #expect(throws: ReplSettingError.self) { try applyReplSetting(key: "nope", value: "1", to: &settings) }
        #expect(throws: SamplingError.self) { try applyReplSetting(key: "temp", value: "-1", to: &settings) }
        #expect(throws: SamplingError.self) { try applyReplSetting(key: "top-p", value: "0", to: &settings) }
        #expect(settings == before, "a rejected setting changes nothing")
    }

    // MARK: Streaming and the transcript (SmolLM2)

    @Test("the streaming callback sees every token, its pieces equal the buffered reply, and reset keeps a system message",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), smolLM2Hint))
    func streamingCallback() throws {
        let (_, weights, tokenizer) = try Self.smolLM2()
        var streamed = try ChatConversation(
            backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer, preset: .smollm2)
        var pieces: [String] = []
        let turn = try streamed.respond(to: "Name a primary color.", maxNewTokens: 5) { piece in
            pieces.append(piece)
            return true
        }
        #expect(pieces.count == turn.result.tokens.count, "one callback per generated token")
        #expect(pieces.joined() + turn.result.trailingText == turn.reply)

        var buffered = try ChatConversation(
            backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer, preset: .smollm2)
        let expected = try buffered.respond(to: "Name a primary color.", maxNewTokens: 5)
        #expect(turn.result.tokens == expected.result.tokens)
        #expect(turn.reply == expected.reply)

        let system = "Answer in one word."
        var withSystem = try ChatConversation(
            backend: try CPUModel(weights: weights, capacity: 256), tokenizer: tokenizer, preset: .smollm2, system: system)
        #expect(withSystem.messages.first == ChatMessage(role: .system, content: system))
        _ = try withSystem.respond(to: "Hi.", maxNewTokens: 1)
        #expect(withSystem.messages.count == 3)
        try withSystem.reset()
        #expect(withSystem.messages == [ChatMessage(role: .system, content: system)])
        #expect(withSystem.session.cachedTokenIDs.isEmpty)
    }

    @Test("the REPL streams pieces before the turn report, applies /set, reports errors and clears on /clear",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), smolLM2Hint))
    func replStreamsAndCommands() throws {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let lines = [
            "/help", "/show", "/set max-tokens 5", "Once upon a time", "/set temp -1", "/clear", "/bye",
        ]
        var index = 0
        var events: [String] = []
        var stdout = ""
        var options = ReplOptions()
        options.backend = .cpu
        options.contextLength = 256
        options.maxTokens = 2
        let entries = try runRepl(
            path: url.path, options: options,
            readLine: {
                guard index < lines.count else { return nil }
                defer { index += 1 }
                return lines[index]
            },
            emit: { piece in
                stdout += piece
                events.append("text:" + piece)
            },
            prompt: { events.append("prompt:" + $0) },
            report: { events.append("report:" + $0) })
        let reports = events.filter { $0.hasPrefix("report:") }.map { String($0.dropFirst("report:".count)) }

        #expect(entries.count == 1)
        #expect(entries[0].completionTokens <= 5 && entries[0].completionTokens > 0)
        #expect(stdout == entries[0].reply + "\n")
        #expect(events.filter { $0.hasPrefix("prompt:") } == Array(repeating: "prompt:>>> ", count: lines.count))
        let turnReport = try #require(events.firstIndex { $0.hasPrefix("report:turn 1") })
        let textEvents = events.indices.filter { events[$0].hasPrefix("text:") }
        #expect(textEvents.count > 1, "the reply arrived in pieces, not one buffered write")
        #expect(textEvents.allSatisfy { $0 < turnReport }, "every piece is emitted before the turn report")
        #expect(reports.contains { $0.hasPrefix("commands ") && $0.contains("/set") })
        #expect(reports.contains { $0.hasPrefix("settings ") && $0.contains("max-tokens 2") })
        #expect(reports.contains { $0.hasPrefix("set ") && $0.contains("max-tokens = 5") })
        #expect(reports.contains { $0.hasPrefix("error ") && $0.contains("temperature") })
        #expect(reports.contains { $0.hasPrefix("clear ") })
        #expect(reports.last == "repl          1 turn")
        #expect(!stdout.contains("/help") && !stdout.contains("settings"), "command output never goes to standard output")
    }

    @Test("multiline input between \"\"\" lines is one message, with continuation prompts and a system header",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), smolLM2Hint))
    func replMultiline() throws {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let lines = ["\"\"\"", "Name a", "primary color.", "\"\"\"", "/bye"]
        var index = 0
        var prompts: [String] = []
        var reports: [String] = []
        var stdout = ""
        var options = ReplOptions()
        options.backend = .cpu
        options.contextLength = 256
        options.maxTokens = 1
        options.system = "Answer in one word."
        let entries = try runRepl(
            path: url.path, options: options,
            readLine: {
                guard index < lines.count else { return nil }
                defer { index += 1 }
                return lines[index]
            },
            emit: { stdout += $0 },
            prompt: { prompts.append($0) },
            report: { reports.append($0) })
        #expect(entries.count == 1)
        #expect(entries[0].userText == "Name a\nprimary color.")
        #expect(prompts == [">>> ", "... ", "... ", "... ", ">>> "])
        #expect(stdout == entries[0].reply + "\n")
        #expect(reports.contains { $0.hasPrefix("system ") && $0.contains("Answer in one word.") })
        #expect(reports.last == "repl          1 turn")
    }
}
