// M13 tests, part 5: the engine host, the thread between the server's connections and the scheduler (plan 7.11 and 7.12, decisions D13
// and D19; course P045).
//
// Hermetic: a backend with no model in it for the rules of the mailbox (what waits for what, what a failure leaves behind), and tiny real
// models on the CPU for the property that matters to a client: whatever the other connections do, a request gets what `GenerationSession`
// gives it alone, including when its reader stops early while the engine has run ahead.
//
// The tests that need two things to happen together do not sleep and hope. The backend's `beforeStep` hook holds a forward pass open, the
// test waits until the engine has *received* the requests it needs (`EngineStatistics.submitted`), and only then lets the pass go.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M13 · The engine host: one engine thread, many connections")
struct EngineHostTests {
    private static let eos = ToyTokenizer.eos
    /// 1 is followed by 2, 2 by 3, and so on: a chain with no end, from any starting point below 200.
    private static let chain = Dictionary(uniqueKeysWithValues: (1..<200).map { ($0, $0 + 1) })

    private static func host(
        _ backend: any BatchDecoderBackend, tokenizer: Tokenizer? = nil, budget: Int = 32, chunk: Int = 16
    ) throws -> EngineHost {
        try EngineHost(
            backend: backend, tokenizer: try tokenizer ?? ToyTokenizer.tokenizer(), preset: .smollm2,
            configuration: SchedulerConfiguration(maxBatchTokens: budget, prefillChunk: chunk),
            info: EngineInfo(modelName: "tiny", architecture: "llama", created: 0, backend: "cpu", model: backend))
    }

    // MARK: One request

    @Test("one request: the pieces reach the reader in order as the engine samples them, and the engine's counters add up")
    func oneRequest() throws {
        let backend = ScriptedBatchBackend(slots: 2, successors: [72: 105, 105: 33, 33: Self.eos])
        let host = try Self.host(backend)
        var pieces: [String] = []
        let result = try host.generate(promptTokens: [72], maxNewTokens: 10, sampling: .greedy) { pieces.append($0); return true }
        #expect(pieces == ["i", "!"] && result.tokens == [105, 33] && result.text == "i!" && result.finishReason == .eos)
        #expect(result.promptTokens == 1 && result.cachedTokens == 0 && result.decodeSteps == 2)
        // The pass that ended the request is already counted when the caller has its result.
        let statistics = host.statistics
        #expect(statistics.submitted == 1 && statistics.steps == 3 && statistics.tokens == 3, "\(statistics)")
        #expect(statistics.peakSequences == 1 && statistics.running == 0 && statistics.queued == 0)
        #expect(host.info.slots == 2 && host.info.contextLength == backend.capacity && host.info.kvCacheBytes > 0)
    }

    @Test("a prompt that fills the context runs and ends with nothing to say, and the limits are the session's")
    func limits() throws {
        let backend = ScriptedBatchBackend(slots: 1, capacity: 6, successors: Self.chain)
        let host = try Self.host(backend)
        let full = try host.generate(promptTokens: [1, 2, 3, 4, 5, 6], maxNewTokens: 9, sampling: .greedy) { _ in true }
        #expect(full.tokens.isEmpty && full.finishReason == .length, "no room is left for a token, so the limit becomes zero")
        let two = try host.generate(promptTokens: [1, 2, 3, 4], maxNewTokens: 9, sampling: .greedy) { _ in true }
        #expect(two.tokens == [5, 6] && two.finishReason == .length, "the limit is clamped to the room that is left, so the slot is never found full")
        let zero = try host.generate(promptTokens: [1], maxNewTokens: 0, sampling: .greedy) { _ in true }
        #expect(zero.tokens.isEmpty && zero.finishReason == .length)
    }

    @Test("a request that cannot run is refused with a typed error, from the caller's thread or from the engine's, and the host goes on")
    func refusals() throws {
        let backend = ScriptedBatchBackend(slots: 1, capacity: 8, successors: Self.chain)
        let host = try Self.host(backend)
        #expect(throws: EngineHostError.emptyPrompt) { try host.generate(promptTokens: [], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        #expect(throws: EngineHostError.contextExceeded(prompt: 9, capacity: 8)) {
            try host.generate(promptTokens: Array(1...9), maxNewTokens: 3, sampling: .greedy) { _ in true }
        }
        // These two are refused by the scheduler, on the engine thread, and come back through the ticket.
        #expect(throws: SamplingError.self) {
            try host.generate(promptTokens: [1], maxNewTokens: 3, sampling: SamplingParams(temperature: -1)) { _ in true }
        }
        #expect(throws: ModelError.invalidToken(266, vocabularySize: 266)) {
            try host.generate(promptTokens: [1, 266], maxNewTokens: 3, sampling: .greedy) { _ in true }
        }
        #expect(try host.generate(promptTokens: [1], maxNewTokens: 3, sampling: .greedy) { _ in true }.tokens == [2, 3, 4])
        #expect(throws: SchedulerError.self) { try Self.host(ScriptedBatchBackend(slots: 4), budget: 3) }
    }

    // MARK: A reader that stops

    static let denseSpec = TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true)

    @Test("a reader that stops after k tokens gets the result the session gives for the same stop, however far ahead the engine ran",
          arguments: [1, 2, 5, 9, 40], [false, true])
    func readerStops(_ k: Int, _ slow: Bool) throws {
        let file = try TinyModel(Self.denseSpec).file()
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let host = try Self.host(try CPUBatchModel(weights: weights, capacity: 64, slots: 2, maxBatchSize: 8), tokenizer: tokenizer, budget: 8)
        let request = GenerationRequest(promptTokens: [72, 105, 33, 10], maxNewTokens: 9,
                                        sampling: SamplingParams(temperature: 0.9, topK: 40, seed: 3))
        var seen = 0
        var pieces: [String] = []
        let result = try host.generate(promptTokens: request.promptTokens, maxNewTokens: request.maxNewTokens, sampling: request.sampling) { piece in
            seen += 1
            pieces.append(piece)
            if slow { Thread.sleep(forTimeInterval: 0.002) }          // the engine finishes the request long before the reader is done
            return seen < k
        }
        var session = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 64), tokenizer: tokenizer)
        var count = 0
        let expected = try session.generate(request) { _, _ in count += 1; return count < k }

        BatchSchedulerTests.expectSame(result, expected, "stop after \(k)")
        #expect(result.cachedTokens == expected.cachedTokens)
        #expect(pieces.joined() + result.trailingText == result.text, "the text is what the reader saw, then what the decoder held back")
        #expect(pieces.count == result.tokens.count, "the result holds exactly the tokens the reader consumed")
        if expected.tokens.count >= k {
            #expect(result.finishReason == .cancelled && result.tokens.count == k, "a stop on any token, the last allowed one included, is a cancellation")
        }
    }

    @Test("a reader whose write fails ends its request: the error comes back, the engine stops generating for it, and the slot serves the next one")
    func readerFails() throws {
        struct Broken: Error, Equatable {}
        // A flat model says token 0 for ever and the limit is far away, so only a cancellation can end the request in time. Each pass
        // takes half a millisecond, so the engine cannot run far ahead of a reader that fails at its second piece.
        let backend = ScriptedBatchBackend(slots: 1, capacity: 100_000)
        backend.beforeStep = { _ in Thread.sleep(forTimeInterval: 0.0005) }
        let host = try Self.host(backend)
        var calls = 0
        #expect(throws: Broken.self) {
            try host.generate(promptTokens: [7], maxNewTokens: 90_000, sampling: .greedy) { _ in
                calls += 1
                if calls == 2 { throw Broken() }
                return true
            }
        }
        #expect(calls == 2, "the reader is not called again after it failed")
        let next = try host.generate(promptTokens: [8], maxNewTokens: 2, sampling: .greedy) { _ in true }
        #expect(next.tokens == [0, 0], "the slot of the failed request is free and consistent")
        let statistics = host.statistics
        #expect(statistics.tokens < 5_000, "the engine did not run the failed request to its limit: \(statistics.tokens) tokens")
        #expect(statistics.running == 0 && statistics.queued == 0)
    }

    // MARK: Several callers

    @Test("callers on separate threads, more of them than slots, each get what the session gives that request alone",
          arguments: [1, 3])
    func concurrentCallers(_ slots: Int) throws {
        let file = try TinyModel(Self.denseSpec).file()
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let capacity = 24
        let host = try Self.host(try CPUBatchModel(weights: weights, capacity: capacity, slots: slots, maxBatchSize: 8),
                                 tokenizer: tokenizer, budget: 8, chunk: 3)
        let arrivals = BatchSchedulerTests.workload(seed: 11, count: 8, maxPrompt: 20)
        let workers = arrivals.map { arrival in
            Worker { () throws -> GenerationResult in
                var seen = 0
                return try host.generate(promptTokens: arrival.request.promptTokens, maxNewTokens: arrival.request.maxNewTokens,
                                         sampling: arrival.request.sampling) { _ in
                    seen += 1
                    return arrival.cancelAfter.map { seen < $0 } ?? true
                }
            }
        }
        for (index, arrival) in arrivals.enumerated() {
            guard let outcome = workers[index].outcome() else { Issue.record("request \(index) did not finish"); continue }
            // The host keeps the limit within the room the prompt leaves, so that a full slot is never what ends a request.
            var clamped = arrival
            clamped.request.maxNewTokens = max(0, min(arrival.request.maxNewTokens, capacity - arrival.request.promptTokens.count))
            let expected = try BatchSchedulerTests.expected(clamped, file: file, kind: .cpu, capacity: capacity)
            BatchSchedulerTests.expectSame(try outcome.get(), expected, "\(slots) slots, request \(index)")
        }
        #expect(host.statistics.submitted == arrivals.count)
    }

    @Test("requests that are in the engine together share forward passes: a pass holds every one of them, and each gets its own tokens")
    func requestsShareThePasses() throws {
        let backend = ScriptedBatchBackend(slots: 3, successors: Self.chain)
        let gate = DispatchSemaphore(value: 0)
        let first = Locked(true)
        // Hold the very first forward pass open until all three requests have reached the engine.
        backend.beforeStep = { _ in if first.with({ let was = $0; $0 = false; return was }) { gate.wait() } }
        defer { gate.signal() }                                    // whatever happens, the engine thread is let go
        let host = try Self.host(backend)
        let starts = [1, 20, 40]
        let workers = starts.map { start in
            Worker { try host.generate(promptTokens: [start], maxNewTokens: 8, sampling: .greedy) { _ in true } }
        }
        #expect(waitUntil { host.statistics.submitted == 3 }, "the three requests reached the engine")
        gate.signal()
        for (start, worker) in zip(starts, workers) {
            let result = try #require(worker.outcome()).get()
            #expect(result.tokens == (1...8).map { start + $0 } && result.finishReason == .length)
        }
        let statistics = host.statistics
        #expect(statistics.peakSequences == 3, "one pass held all three requests: \(statistics)")
        // A request is one prefill pass and seven decode passes. Alone they would take 24 passes; together 8, or 9 when the first one
        // started a pass before the others reached the engine.
        #expect(statistics.steps <= 9 && statistics.tokens == 24, "\(statistics)")
    }

    @Test("more requests than slots wait in a queue and run when a slot is free")
    func queueing() throws {
        let backend = ScriptedBatchBackend(slots: 1, successors: Self.chain)
        let gate = DispatchSemaphore(value: 0)
        let first = Locked(true)
        backend.beforeStep = { _ in if first.with({ let was = $0; $0 = false; return was }) { gate.wait() } }
        defer { gate.signal() }
        let host = try Self.host(backend)
        let workers = (0..<4).map { index in
            Worker { try host.generate(promptTokens: [10 * (index + 1)], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        }
        #expect(waitUntil { host.statistics.submitted == 4 })
        gate.signal()
        for (index, worker) in workers.enumerated() {
            let result = try #require(worker.outcome()).get()
            #expect(result.tokens == (1...3).map { 10 * (index + 1) + $0 })
        }
        let statistics = host.statistics
        #expect(statistics.peakSequences == 1, "one slot: the requests ran one at a time")
        // Each request is one prompt token and three generated (the last one is not fed back): three passes. Four requests: twelve.
        #expect(statistics.steps == 12 && statistics.tokens == 12, "\(statistics)")
    }

    @Test("a reader that does not read does not hold up the engine: another request finishes while the first reader is stuck")
    func stuckReader() throws {
        let backend = ScriptedBatchBackend(slots: 1, successors: Self.chain)
        let host = try Self.host(backend)
        let inside = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        defer { release.signal() }
        let stuck = Worker { () throws -> GenerationResult in
            let waited = Locked(false)
            return try host.generate(promptTokens: [1], maxNewTokens: 5, sampling: .greedy) { _ in
                if !waited.with({ let was = $0; $0 = true; return was }) { inside.signal(); release.wait() }
                return true
            }
        }
        #expect(inside.wait(timeout: .now() + 30) == .success, "the first reader is inside its callback and stays there")
        // One slot. The first request's tokens are all in its ticket by now or soon will be; its slot is free as soon as the engine has
        // sampled them, whether or not anybody reads them. If the engine waited for the reader, this would never finish.
        let other = Worker { try host.generate(promptTokens: [30], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        let result = try #require(other.outcome(within: 30), "the second request finished while the first reader was stuck").get()
        #expect(result.tokens == [31, 32, 33])
        release.signal()
        #expect(try #require(stuck.outcome()).get().tokens == [2, 3, 4, 5, 6])
    }

    @Test("a request that fails ends with its error, the requests beside it finish as they would alone, and the host serves on")
    func failureIsIsolated() throws {
        let backend = ScriptedBatchBackend(slots: 3, successors: Self.chain)
        backend.failsOn = { $0.token == 99 }
        let gate = DispatchSemaphore(value: 0)
        let first = Locked(true)
        backend.beforeStep = { _ in if first.with({ let was = $0; $0 = false; return was }) { gate.wait() } }
        defer { gate.signal() }
        let host = try Self.host(backend)
        let good = Worker { try host.generate(promptTokens: [10], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        let bad = Worker { try host.generate(promptTokens: [5, 99], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        let alsoGood = Worker { try host.generate(promptTokens: [20, 21], maxNewTokens: 3, sampling: .greedy) { _ in true } }
        #expect(waitUntil { host.statistics.submitted == 3 })
        gate.signal()
        #expect(throws: ScriptedBatchBackend.Failure.self) { try #require(bad.outcome()).get() }
        #expect(try #require(good.outcome()).get().tokens == [11, 12, 13])
        #expect(try #require(alsoGood.outcome()).get().tokens == [22, 23, 24])
        backend.failsOn = nil
        #expect(try host.generate(promptTokens: [40], maxNewTokens: 2, sampling: .greedy) { _ in true }.tokens == [41, 42])
    }

    // MARK: Ending

    @Test("dropping the host ends the engine thread and releases the model before the host is gone")
    func shutdown() throws {
        weak var released: ScriptedBatchBackend?
        do {
            let backend = ScriptedBatchBackend(slots: 1, successors: Self.chain)
            released = backend
            let host = try Self.host(backend)
            #expect(try host.generate(promptTokens: [1], maxNewTokens: 2, sampling: .greedy) { _ in true }.tokens == [2, 3])
        }
        #expect(released == nil, "the engine thread let go of the backend before the host's deinit returned")

        // A host that never ran a request ends as cleanly.
        weak var idle: ScriptedBatchBackend?
        do {
            let backend = ScriptedBatchBackend(slots: 1)
            idle = backend
            _ = try Self.host(backend)
        }
        #expect(idle == nil)
    }

    @Test("a host cannot be built over a backend and a scheduler that disagree, and a bad slot count is a typed error")
    func construction() throws {
        #expect(throws: ModelError.self) { try Self.host(ScriptedBatchBackend(slots: 1, vocabularySize: 100)) }
        #expect(EngineHostError.invalidSlots(0).description.contains("--slots 0"))
        #expect(EngineHost.defaultSlots(for: .metal) == 4 && EngineHost.defaultSlots(for: .cpu) == 1)
    }
}
