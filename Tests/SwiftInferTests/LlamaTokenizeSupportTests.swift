// Test support, tested: how the live-oracle tests launch `llama-tokenize`.
//
// A launch can die of a signal that has nothing to do with tokenizing (see `LlamaTokenize.Crash`). The launcher tries again,
// and these tests keep that promise narrow: only a crash is repeated, only a few times, and nothing else is.

import Foundation
import Testing

@Suite("Test support · the llama-tokenize launcher")
struct LlamaTokenizeSupportTests {
    @Test("a launch that crashed is made again, and its result is used when a later attempt works")
    func retriesACrash() throws {
        var calls = 0
        let value = try LlamaTokenize.retryingCrashes(pause: 0) { () -> Int in
            calls += 1
            if calls < 3 { throw LlamaTokenize.Crash(signal: 10, inputBytes: 5) }
            return 42
        }
        #expect(value == 42 && calls == 3)
    }

    @Test("a launch that keeps crashing is tried three times in all and then fails with the crash")
    func givesUp() {
        var calls = 0
        #expect(throws: LlamaTokenize.Crash.self) {
            try LlamaTokenize.retryingCrashes(pause: 0) { () -> Int in
                calls += 1
                throw LlamaTokenize.Crash(signal: 10, inputBytes: 5)
            }
        }
        #expect(calls == 3)
    }

    @Test("an ordinary failure is thrown at once and never repeated")
    func doesNotRetryOtherFailures() {
        var calls = 0
        #expect(throws: LlamaTokenize.Failure.self) {
            try LlamaTokenize.retryingCrashes(pause: 0) { () -> Int in
                calls += 1
                throw LlamaTokenize.Failure(description: "exited with status 1")
            }
        }
        #expect(calls == 1)
    }

    @Test("a crash names the signal, so that the next report says what happened")
    func crashMessage() {
        let message = LlamaTokenize.Crash(signal: 10, inputBytes: 79_258).description
        #expect(message.contains("signal 10") && message.contains("79258") && message.contains("SIGBUS"))
    }

    @Test("a first launch that works does not change the answers: the same text gives the same IDs before and after",
          .enabled(if: LlamaTokenize.isAvailable, LlamaTokenize.hint),
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func launcherWorks() throws {
        let model = try #require(ModelFiles.url(for: .smolLM2Q8))
        let first = try LlamaTokenize.ids(model: model, input: Array("Hello, world".utf8))
        let second = try LlamaTokenize.ids(model: model, input: Array("Hello, world".utf8))
        #expect(first == second && !first.isEmpty)
    }
}
