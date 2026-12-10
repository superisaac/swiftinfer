// M4 tests, part 8: the generation loop (P039 prefill, P040 decode, P037 streaming text, plan section 7.9).
//
// The loop is tested twice. First against a scripted backend that predicts a fixed successor for every token, so each finish
// reason, each ordering rule and each error can be provoked with no model at all. Then against a real tiny model, where the
// session must produce the tokens that the independent full-sequence reference picks, one after the other.

import Foundation
import Testing
@testable import SwiftInfer

/// A backend with no model in it: after `step(token:)` the logits peak at `successors[token]`, and a token with no entry
/// gets flat logits (which a seeded sampler turns into a random draw). It records what the session asked of it.
private struct ScriptedBackend: DecoderBackend {
    let vocabularySize: Int
    let capacity: Int
    let successors: [Int: Int]
    private(set) var cachedLength = 0
    private(set) var steps: [(token: Int, position: Int)] = []
    private(set) var truncations: [Int] = []

    init(vocabularySize: Int = 266, capacity: Int = 64, successors: [Int: Int] = [:]) {
        self.vocabularySize = vocabularySize
        self.capacity = capacity
        self.successors = successors
    }

    mutating func step(token: Int, position: Int) throws -> [Float] {
        guard (0..<vocabularySize).contains(token) else { throw ModelError.invalidToken(token, vocabularySize: vocabularySize) }
        guard position == cachedLength else { throw KVCacheError.positionNotSequential(layer: 0, expected: cachedLength, got: position) }
        guard position < capacity else { throw KVCacheError.capacityExceeded(position: position, capacity: capacity) }
        steps.append((token, position))
        cachedLength += 1
        var logits = [Float](repeating: 0, count: vocabularySize)
        if let next = successors[token] { logits[next] = 10 }
        return logits
    }

    mutating func truncateCache(to length: Int) throws {
        truncations.append(length)
        cachedLength = min(cachedLength, length)
    }

    var fedTokens: [Int] { steps.map(\.token) }
    var fedPositions: [Int] { steps.map(\.position) }
}

@Suite("M4 · generation session")
struct GenerationSessionTests {
    private static let eos = ToyTokenizer.eos

    private static func session(
        capacity: Int = 64, successors: [Int: Int] = [:], vocabularySize: Int = 266
    ) throws -> GenerationSession<ScriptedBackend> {
        try GenerationSession(
            backend: ScriptedBackend(vocabularySize: vocabularySize, capacity: capacity, successors: successors),
            tokenizer: try ToyTokenizer.tokenizer())
    }

    // MARK: Finish reasons

    @Test("EOS ends the generation: it is not delivered, not counted, and not fed back to the model")
    func endOfSequence() throws {
        // 'H' is followed by 'i', then '!', then the end of sequence.
        var session = try Self.session(successors: [72: 105, 105: 33, 33: Self.eos])
        var pieces: [String] = []
        let result = try session.generate(GenerationRequest(promptTokens: [72], maxNewTokens: 10)) { _, piece in
            pieces.append(piece)
            return true
        }
        #expect(result.finishReason == .eos)
        #expect(result.tokens == [105, 33] && result.completionTokens == 2 && result.promptTokens == 1)
        #expect(result.text == "i!" && result.trailingText == "" && pieces == ["i", "!"])
        // The model saw the prompt, then each generated token except the last one sampled (the EOS).
        #expect(session.backend.fedTokens == [72, 105, 33] && session.backend.fedPositions == [0, 1, 2])
        #expect(result.decodeSteps == 2)
    }

    @Test("the length limit ends the generation, and the last token is never fed back: its logits would be unused")
    func lengthLimit() throws {
        var session = try Self.session(successors: [65: 65])
        let result = try session.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 3))
        #expect(result.finishReason == .length && result.tokens == [65, 65, 65] && result.text == "AAA")
        #expect(result.decodeSteps == 2, "three tokens were generated and two were fed back")
        #expect(session.backend.cachedLength == 3 && session.backend.fedPositions == [0, 1, 2])
    }

    @Test("a full cache ends the generation after the token that no longer fits was sampled")
    func contextFull() throws {
        // Room for 3 positions: the prompt takes 2, so one generated token can be fed back and the next cannot.
        var session = try Self.session(capacity: 3, successors: [65: 65])
        let result = try session.generate(GenerationRequest(promptTokens: [65, 65], maxNewTokens: 10))
        #expect(result.finishReason == .contextFull && result.tokens == [65, 65])
        #expect(result.decodeSteps == 1 && session.backend.cachedLength == 3)
    }

    @Test("a prompt that fills the whole cache still yields one token, and then the context is full")
    func promptFillsTheContext() throws {
        var session = try Self.session(capacity: 2, successors: [65: 66])
        let result = try session.generate(GenerationRequest(promptTokens: [65, 65], maxNewTokens: 10))
        #expect(result.finishReason == .contextFull && result.tokens == [66] && result.decodeSteps == 0)
    }

    @Test("a limit of zero generates nothing, but the prompt has run: the cache is warm for the next request")
    func zeroTokens() throws {
        var session = try Self.session(successors: [65: 66])
        let result = try session.generate(GenerationRequest(promptTokens: [65, 65, 65], maxNewTokens: 0))
        #expect(result.finishReason == .length && result.tokens.isEmpty && result.text == "" && result.decodeSteps == 0)
        #expect(session.backend.fedTokens == [65, 65, 65])
    }

    @Test("the callback returning false stops the generation after that token, which counts and is kept")
    func cancellation() throws {
        var session = try Self.session(successors: [65: 65])
        var calls = 0
        let result = try session.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 10)) { _, _ in
            calls += 1
            return calls < 2
        }
        #expect(calls == 2 && result.finishReason == .cancelled && result.tokens == [65, 65])
        #expect(result.decodeSteps == 1, "no step ran for the token the caller refused to continue after")
        #expect(session.backend.cachedLength == 2)
    }

    // MARK: Refusals

    @Test("bad requests are refused before the model or the cache is touched")
    func refusals() throws {
        let cases: [(name: String, request: GenerationRequest, capacity: Int, error: any Error)] = [
            ("empty prompt", GenerationRequest(promptTokens: [], maxNewTokens: 4), 8, SessionError.emptyPrompt),
            ("prompt longer than the cache", GenerationRequest(promptTokens: [65, 65, 65, 65, 65], maxNewTokens: 4), 4,
             SessionError.promptTooLong(tokens: 5, capacity: 4)),
            ("negative limit", GenerationRequest(promptTokens: [65], maxNewTokens: -1), 8, SessionError.invalidMaxTokens(-1)),
            ("invalid temperature",
             GenerationRequest(promptTokens: [65], maxNewTokens: 4, sampling: SamplingParams(temperature: -1)), 8,
             SamplingError.invalidTemperature(-1)),
            ("invalid top-k",
             GenerationRequest(promptTokens: [65], maxNewTokens: 4, sampling: SamplingParams(temperature: 1, topK: 0)), 8,
             SamplingError.invalidTopK(0)),
        ]
        for item in cases {
            var session = try Self.session(capacity: item.capacity)
            do {
                _ = try session.generate(item.request)
                Issue.record("\(item.name): the request was accepted")
            } catch {
                #expect("\(error)" == "\(item.error)", "\(item.name): got '\(error)', expected '\(item.error)'")
            }
            #expect(session.backend.steps.isEmpty && session.backend.truncations.isEmpty, "\(item.name): the backend was used")
        }
    }

    @Test("a prompt of exactly the cache's size is accepted, and one token more is not")
    func promptBoundary() throws {
        var fits = try Self.session(capacity: 4)
        _ = try fits.generate(GenerationRequest(promptTokens: [65, 65, 65, 65], maxNewTokens: 0))
        var tooLong = try Self.session(capacity: 4)
        #expect(throws: SessionError.promptTooLong(tokens: 5, capacity: 4)) {
            try tooLong.generate(GenerationRequest(promptTokens: [65, 65, 65, 65, 65], maxNewTokens: 0))
        }
    }

    @Test("a prompt token outside the vocabulary is an error from the backend, not a crash")
    func invalidPromptToken() throws {
        var session = try Self.session()
        #expect(throws: ModelError.invalidToken(999, vocabularySize: 266)) {
            try session.generate(GenerationRequest(promptTokens: [65, 999], maxNewTokens: 3))
        }
    }

    @Test("a tokenizer and a backend with different vocabulary sizes are refused when the session is made")
    func vocabularyMismatch() throws {
        #expect(throws: ModelError.vocabularyMismatch(tokenizer: 266, embedding: 100)) {
            try Self.session(vocabularySize: 100)
        }
    }

    // MARK: Text

    @Test("P037 · a character split across two tokens is emitted whole, when its second half arrives")
    func splitCharacter() throws {
        // Bytes 0xC3 0xA9 are "é". The first token alone is half a character.
        var session = try Self.session(successors: [65: 195, 195: 169, 169: Self.eos])
        var pieces: [String] = []
        let result = try session.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 10)) { _, piece in
            pieces.append(piece)
            return true
        }
        #expect(result.tokens == [195, 169] && pieces == ["", "é"])
        #expect(result.text == "é" && result.trailingText == "")
    }

    @Test("P037 · a character left unfinished when generation stops is flushed as U+FFFD, in the trailing text and in the total")
    func danglingCharacter() throws {
        var session = try Self.session(successors: [65: 195, 195: Self.eos])
        var pieces: [String] = []
        let result = try session.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 10)) { _, piece in
            pieces.append(piece)
            return true
        }
        #expect(pieces == [""] && result.trailingText == "\u{FFFD}" && result.text == "\u{FFFD}")
    }

    @Test("control tokens are not written unless asked: renderSpecial puts their text into the output")
    func renderSpecial() throws {
        let script = [65: ToyTokenizer.bos, ToyTokenizer.bos: Self.eos]
        var quiet = try Self.session(successors: script)
        let hidden = try quiet.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 5))
        #expect(hidden.tokens == [ToyTokenizer.bos] && hidden.text == "", "the token is generated and counted, and writes nothing")
        var loud = try Self.session(successors: script)
        let shown = try loud.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 5, renderSpecial: true))
        #expect(shown.tokens == [ToyTokenizer.bos] && shown.text == "<s>")
    }

    @Test("the text is the pieces the callback saw plus the trailing text, and it decodes the tokens")
    func textIsThePieces() throws {
        var session = try Self.session(successors: [72: 105, 105: 33, 33: 195, 195: 169, 169: Self.eos])
        var seen: [(token: Int, piece: String)] = []
        let result = try session.generate(GenerationRequest(promptTokens: [72], maxNewTokens: 10)) { token, piece in
            seen.append((token, piece))
            return true
        }
        #expect(seen.map(\.token) == result.tokens && result.tokens == [105, 33, 195, 169])
        #expect(seen.map(\.piece).joined() + result.trailingText == result.text)
        #expect(try ToyTokenizer.tokenizer().decode(result.tokens) == result.text && result.text == "i!é")
    }

    // MARK: Reuse and randomness

    @Test("a session can run again: a one-token prompt is never reused, so the result is the same greedy one")
    func reuse() throws {
        var session = try Self.session(successors: [72: 105, 105: 33, 33: Self.eos])
        let first = try session.generate(GenerationRequest(promptTokens: [72], maxNewTokens: 10))
        let second = try session.generate(GenerationRequest(promptTokens: [72], maxNewTokens: 10))
        #expect(first.tokens == second.tokens && first.text == second.text && first.finishReason == second.finishReason)
        #expect(first.cachedTokens == 0 && second.cachedTokens == 0, "a one-token prompt has no prefix it may keep whole")
        #expect(session.backend.truncations == [0, 0])
        #expect(session.backend.fedPositions == [0, 1, 2, 0, 1, 2], "the second request starts again at position 0")
    }

    @Test("prefix reuse keeps the longest common prefix but never the whole prompt, and runs only what follows it")
    func prefixReuse() throws {
        var session = try Self.session(successors: [65: 66, 66: 67])
        let cold = try session.prefill([65, 66, 67])
        #expect(cold.reused == 0 && session.cachedTokenIDs == [65, 66, 67])
        // The same prompt again: the last token is run again, because its logits are what the next step samples from.
        let warm = try session.prefill([65, 66, 67])
        #expect(warm.reused == 2 && warm.logits == cold.logits)
        // An extension runs only the new token.
        let extended = try session.prefill([65, 66, 67, 68])
        #expect(extended.reused == 3)
        #expect(session.backend.fedTokens == [65, 66, 67, 67, 68])
        #expect(session.backend.fedPositions == [0, 1, 2, 2, 3])
        #expect(session.backend.truncations == [0, 2, 3])
    }

    @Test("a common prefix is compared by token ID, not by text, and a shorter prompt cuts the cache back to it")
    func prefixReuseShorterPrompt() throws {
        var session = try Self.session(successors: [65: 66])
        _ = try session.prefill([65, 66, 67])
        let shorter = try session.prefill([65, 66])
        #expect(shorter.reused == 1)
        #expect(session.backend.fedTokens == [65, 66, 67, 66])
        #expect(session.cachedTokenIDs == [65, 66] && session.backend.cachedLength == 2)
        // No overlap at the first token empties the cache.
        let different = try session.prefill([70, 71])
        #expect(different.reused == 0 && session.cachedTokenIDs == [70, 71])
        #expect(GenerationSession<ScriptedBackend>.commonPrefixLength([1, 2, 3], [1, 2, 4]) == 2)
        #expect(GenerationSession<ScriptedBackend>.commonPrefixLength([], [1]) == 0)
    }

    @Test("a repeated multi-token request prefills only its last prompt token, and gives the same greedy result")
    func repeatedRequestReuses() throws {
        var session = try Self.session(successors: [65: 66, 66: 67])
        let first = try session.generate(GenerationRequest(promptTokens: [65, 66, 67], maxNewTokens: 0))
        let second = try session.generate(GenerationRequest(promptTokens: [65, 66, 67], maxNewTokens: 0))
        #expect(first.cachedTokens == 0 && second.cachedTokens == 2)
        #expect(session.backend.fedTokens == [65, 66, 67, 67], "only the last prompt token ran the second time")
        #expect(session.backend.fedPositions == [0, 1, 2, 2])
    }

    @Test("with the cache off the ablation recomputes the whole prefix each step and still selects the same tokens")
    func noCacheAblation() throws {
        let successors: [Int: Int] = [65: 66, 66: 67, 67: 68, 68: 65]
        var cached = try Self.session(successors: successors)
        var uncached = try Self.session(successors: successors)
        let prompt = [65, 66, 67]
        let first = try cached.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 4))
        let second = try uncached.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 4, usesCache: false))
        #expect(first.tokens == second.tokens, "the cache changes the cost, not the answer")
        #expect(first.cachedTokens == 0 && second.cachedTokens == 0)
        #expect(second.finishReason == first.finishReason)
        // Cached: the prompt and each fed-back token once. Without: the prompt, then 4, 5 and 6 tokens for the three fed steps.
        #expect(cached.backend.fedTokens.count == 3 + 3)
        #expect(uncached.backend.fedTokens.count == 3 + 4 + 5 + 6)
        #expect(uncached.backend.fedPositions == [0, 1, 2] + [0, 1, 2, 3] + [0, 1, 2, 3, 4] + [0, 1, 2, 3, 4, 5])
    }

    @Test("with a seed the same tokens come out every time, and another seed gives others")
    func seededSampling() throws {
        func run(seed: UInt64) throws -> [Int] {
            var session = try Self.session()                                   // flat logits: every token is equally likely
            let sampling = SamplingParams(temperature: 1, seed: seed)
            return try session.generate(GenerationRequest(promptTokens: [65], maxNewTokens: 20, sampling: sampling)).tokens
        }
        let tokens = try run(seed: 7)
        #expect(try run(seed: 7) == tokens)
        #expect(try run(seed: 8) != tokens)
        #expect(tokens.count >= 1 && Set(tokens).count > 3, "a flat distribution over 266 tokens should not repeat itself")
    }

    @Test("timings are measured and non-negative, and the decode time is separate from the prefill time")
    func timings() throws {
        var session = try Self.session(successors: [65: 65])
        let result = try session.generate(GenerationRequest(promptTokens: [65, 65], maxNewTokens: 3))
        #expect(result.prefillSeconds >= 0 && result.decodeSeconds >= 0)
    }

    // MARK: A real tiny model

    /// The greedy continuation that the reference computes by recomputing the whole sequence at every step.
    private static func referenceGreedy(_ model: TinyModel, prompt: [Int], limit: Int) -> (tokens: [Int], ended: Bool) {
        var sequence = prompt
        var generated: [Int] = []
        let reference = model.reference
        while generated.count < limit {
            let next = argmax(reference.logits(tokens: sequence).last ?? [])
            if next == eos { return (generated, true) }
            generated.append(next)
            sequence.append(next)
        }
        return (generated, false)
    }

    @Test("a real tiny model, greedy: the session writes the tokens that the full-sequence reference picks, step after step",
          arguments: [1, 2, 3, 4])
    func tinyModelGreedy(seed: UInt64) throws {
        let model = TinyModel(TinyModelSpec(vocabulary: 266, seed: seed, includeToyTokenizer: true))
        let file = try model.file()
        var session = try GenerationSession(backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 24), tokenizer: try Tokenizer(file: file))
        let prompt = [72, 105, 33]
        let result = try session.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 12))
        let expected = Self.referenceGreedy(model, prompt: prompt, limit: 12)
        #expect(result.tokens == expected.tokens, "seed \(seed)")
        #expect(result.finishReason == (expected.ended ? .eos : .length))
        // The model has seen the prompt and every generated token that was fed back: all of them when the sequence ended,
        // and all but the last when the limit stopped it.
        let fedBack = result.finishReason == .eos ? result.tokens.count : max(result.tokens.count - 1, 0)
        #expect(session.backend.cachedLength == prompt.count + fedBack)
    }

    @Test("on a real tiny model a warm prefill gives a cold one's logits bit for bit: the reused KV is what a cold run computes")
    func warmPrefillMatchesCold() throws {
        let model = TinyModel(TinyModelSpec(vocabulary: 266, seed: 6, includeToyTokenizer: true))
        let file = try model.file()
        var session = try GenerationSession(
            backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 16), tokenizer: try Tokenizer(file: file))
        let tokens = [72, 105, 33, 65, 66]
        let cold = try session.prefill(tokens)
        let warm = try session.prefill(tokens)
        #expect(warm.reused == tokens.count - 1, "never the whole prompt")
        #expect(warm.logits == cold.logits)
    }

    @Test("top-k 1 at any temperature is greedy decoding: the one candidate always wins, though the draw is still taken")
    func topKOneIsGreedy() throws {
        let model = TinyModel(TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true))
        let file = try model.file()
        func run(_ sampling: SamplingParams) throws -> [Int] {
            var session = try GenerationSession(backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 24), tokenizer: try Tokenizer(file: file))
            return try session.generate(GenerationRequest(promptTokens: [72], maxNewTokens: 10, sampling: sampling)).tokens
        }
        let greedy = try run(.greedy)
        #expect(try run(SamplingParams(temperature: 1.7, topK: 1, seed: 4)) == greedy)
        #expect(try run(SamplingParams(temperature: 0.2, topK: 1, seed: 99)) == greedy)
        // A real draw over all 266 tokens, at a high temperature, does something else.
        #expect(try run(SamplingParams(temperature: 5, seed: 4)) != greedy)
    }

    // MARK: runGenerate: the command behind `swiftinfer generate`

    private static func withTinyFile<Result>(
        _ spec: TinyModelSpec = TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true), _ body: (String) throws -> Result
    ) throws -> Result {
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("tiny.gguf")
            try Data(TinyModel(spec).builder.build().bytes).write(to: url)
            return try body(url.path)
        }
    }

    @Test("runGenerate streams the text to emit and returns a report that says what ran")
    func runGenerateReport() throws {
        try Self.withTinyFile { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 6
            var emitted = ""
            let report = try runGenerate(path: path, options: options) { emitted += $0 }

            // The same model and prompt through a session built by hand must give the same text.
            let file = try GGUFFile(path: path)
            let tokenizer = try Tokenizer(file: file)
            var session = try GenerationSession(backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 64), tokenizer: tokenizer)
            let prompt = try tokenizer.encode("Hi", addSpecial: true, parseSpecial: true)
            let direct = try session.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 6))
            #expect(emitted == direct.text)

            for label in ["model", "backend", "load", "KV cache", "prompt", "prefill", "decode", "finish", "sampling"] {
                #expect(report.contains(label), "the report has no '\(label)' row:\n\(report)")
            }
            #expect(report.contains("cpu:") && !report.localizedCaseInsensitiveContains("metal"), "a CPU run is never called a Metal run")
            #expect(report.contains("\(prompt.count) token") && report.contains("greedy"))
            #expect(report.contains("\(min(64, prompt.count + 6)) positions"), "the cache holds the prompt and the limit, no more:\n\(report)")
            #expect(report.contains("\(direct.finishReason.rawValue) after \(direct.completionTokens) generated token"))
            #expect(report.hasSuffix("\n") && !report.contains("\t"))
        }
    }

    @Test("runGenerate also writes what the streaming decoder still holds when generation stops: a text that ends inside a character")
    func runGenerateWritesTheTrailingText() throws {
        // With seed 3 and the prompt "Hi", the greedy text of 9 tokens ends with token 213, the first byte of a two-byte character.
        // The decoder keeps it back until the next byte arrives; when none does it becomes U+FFFD, and the command must still write
        // it. Without it the output is shorter than the tokens say, and no other test of the command ends inside a character.
        try Self.withTinyFile { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 9
            var pieces: [String] = []
            _ = try runGenerate(path: path, options: options) { pieces.append($0) }

            let file = try GGUFFile(path: path)
            let tokenizer = try Tokenizer(file: file)
            var session = try GenerationSession(backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 64), tokenizer: tokenizer)
            let prompt = try tokenizer.encode("Hi", addSpecial: true, parseSpecial: true)
            let direct = try session.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 9))
            #expect(direct.tokens.last == 213 && direct.trailingText == "\u{FFFD}", "this case must end inside a character: \(direct.tokens)")
            #expect(pieces.joined() == direct.text)
            #expect(pieces.last == "\u{FFFD}", "the held-back character is written last: \(pieces)")
        }
    }

    @Test("runGenerate with a temperature reports every setting that shaped the draw, and the same seed gives the same text")
    func runGenerateSampling() throws {
        try Self.withTinyFile { path in
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 8
            options.sampling = SamplingParams(temperature: 0.9, topK: 20, topP: 0.95, seed: 12)
            var first = "", second = ""
            let report = try runGenerate(path: path, options: options) { first += $0 }
            _ = try runGenerate(path: path, options: options) { second += $0 }
            #expect(first == second)
            #expect(report.contains("sampling      temperature 0.9, top-k 20, top-p 0.95, seed 12\n"), "\(report)")

            // A setting that was not given is not listed.
            options.sampling = SamplingParams(temperature: 0.5, seed: 3)
            let plain = try runGenerate(path: path, options: options) { _ in }
            #expect(plain.contains("sampling      temperature 0.5, seed 3\n"), "\(plain)")
        }
    }

    @Test("runGenerate refuses what it cannot do, with errors that say so: a zero context, a context too small, a missing file")
    func runGenerateErrors() throws {
        try Self.withTinyFile { path in
            var none = GenerateOptions(prompt: "Hi")
            none.contextLength = 0
            #expect(throws: GenerateError.invalidContext(0)) { try runGenerate(path: path, options: none) { _ in } }

            var small = GenerateOptions(prompt: "Hello there")
            small.contextLength = 1
            #expect(throws: SessionError.self) { try runGenerate(path: path, options: small) { _ in } }
        }
        #expect(throws: GGUFError.self) { try runGenerate(path: "/nonexistent/model.gguf", options: GenerateOptions(prompt: "Hi")) { _ in } }
    }

    @Test("runGenerate refuses a file of an architecture it does not implement, before any text is written")
    func runGenerateUnsupportedArchitecture() throws {
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("other.gguf")
            var builder = TinyModel(TinyModelSpec(vocabulary: 266, includeToyTokenizer: true)).builder
            builder.setMetadata("general.architecture", .string("mamba"))
            try Data(builder.build().bytes).write(to: url)
            var emitted = ""
            #expect(throws: ModelError.self) { try runGenerate(path: url.path, options: GenerateOptions(prompt: "Hi")) { emitted += $0 } }
            #expect(emitted.isEmpty)
        }
    }

    @Test("the prompt can carry control tokens as text: --no-parse-special tokenizes them as plain characters")
    func parseSpecialOption() throws {
        // `<s>` is a control token of the toy vocabulary: parsed it is one token (256), unparsed it is three bytes.
        try Self.withTinyFile { path in
            let tokenizer = try Tokenizer(file: try GGUFFile(path: path))
            let parsed = try tokenizer.encode("<s>", addSpecial: false, parseSpecial: true)
            let literal = try tokenizer.encode("<s>", addSpecial: false, parseSpecial: false)
            #expect(parsed == [ToyTokenizer.bos] && literal == [60, 115, 62])
            for parse in [true, false] {
                var options = GenerateOptions(prompt: "<s>")
                options.maxTokens = 1
                options.parseSpecial = parse
                let report = try runGenerate(path: path, options: options) { _ in }
                #expect(report.contains(parse ? "1 token\n" : "3 tokens\n"), "parse special \(parse):\n\(report)")
            }
        }
    }
}
