// M13 tests, part 4: the continuous-batching scheduler (plan 7.12, decision D19; course P045).
//
// Two kinds of evidence, as for the session in M4. First a backend with no model in it, which predicts a fixed successor for every
// token, so that every rule of the scheduler can be provoked and its batches read: what goes into a step and in what order, which
// slot a request takes, how a request ends, what happens when a batch fails. Then real tiny models on the CPU and the GPU, where the
// property that matters is the one the whole milestone rests on: N requests served together give, each of them, the tokens and the
// text that `GenerationSession` gives it alone, whatever the number of slots, the size of the chunks, the budget of the steps, the
// moment each request arrives and the sampling it asks for.

import Foundation
import Testing
@testable import SwiftInfer

/// What the scheduler's batches looked like, as `(slot, position, wantsLogits)`.
private func shape(_ batch: [BatchItem]) -> [String] {
    batch.map { "\($0.slot):\($0.position)\($0.wantsLogits ? "*" : "")" }
}

@Suite("M13 · The continuous-batching scheduler")
struct BatchSchedulerTests {
    private static let eos = ToyTokenizer.eos

    private static func scheduler(
        _ backend: ScriptedBatchBackend, budget: Int = 32, chunk: Int = 16
    ) throws -> BatchScheduler {
        try BatchScheduler(backend: backend, tokenizer: try ToyTokenizer.tokenizer(),
                           configuration: SchedulerConfiguration(maxBatchTokens: budget, prefillChunk: chunk))
    }

    /// Steps until nothing is left, and returns every completion by request id.
    private static func drain(_ scheduler: BatchScheduler, limit: Int = 1000) -> [RequestID: Result<GenerationResult, any Error>] {
        var done: [RequestID: Result<GenerationResult, any Error>] = [:]
        var steps = 0
        while scheduler.hasWork {
            for completion in scheduler.step() { done[completion.id] = completion.outcome }
            steps += 1
            precondition(steps < limit, "the scheduler does not finish")
        }
        return done
    }

    // MARK: Finishing

    @Test("each request ends as the session would end it, in the same step loop: end of sequence, the token limit, a full slot, a cancellation")
    func finishReasons() throws {
        // 'H' (72) is followed by 'i', then '!', then the end of sequence; 1, 2, 3, ... is a chain with no end; 30, 31, ... too.
        let successors = [72: 105, 105: 33, 33: Self.eos, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 10: 11, 11: 12, 12: 13, 13: 14, 14: 15, 15: 16,
                          16: 17, 17: 18, 18: 19, 19: 20, 20: 21, 21: 22, 30: 31, 31: 32]
        let backend = ScriptedBatchBackend(slots: 5, capacity: 12, successors: successors)
        let scheduler = try Self.scheduler(backend)
        var cancelAt = 0
        let a = try scheduler.submit(GenerationRequest(promptTokens: [72], maxNewTokens: 10))
        let b = try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 3))
        let c = try scheduler.submit(GenerationRequest(promptTokens: Array(10..<20), maxNewTokens: 10))
        let d = try scheduler.submit(GenerationRequest(promptTokens: [30], maxNewTokens: 10)) { _, _ in
            cancelAt += 1
            return cancelAt < 2
        }
        // The callback refuses the very token that the limit allows last: the session checks the callback first, so this is a
        // cancellation, not the limit.
        let e = try scheduler.submit(GenerationRequest(promptTokens: [4], maxNewTokens: 2)) { token, _ in token != 6 }
        let done = Self.drain(scheduler)

        let ra = try done[a]!.get(), rb = try done[b]!.get(), rc = try done[c]!.get(), rd = try done[d]!.get(), re = try done[e]!.get()
        #expect(ra.finishReason == .eos && ra.tokens == [105, 33] && ra.text == "i!" && ra.decodeSteps == 2)
        #expect(rb.finishReason == .length && rb.tokens == [2, 3, 4] && rb.decodeSteps == 2, "the last token is never fed back")
        // Ten prompt tokens in a slot of 12: the first token is fed back, the second too, and the third finds the slot full.
        #expect(rc.finishReason == .contextFull && rc.tokens == [20, 21, 22] && rc.decodeSteps == 2)
        #expect(rd.finishReason == .cancelled && rd.tokens == [31, 32] && rd.decodeSteps == 1, "the token that was refused is still in the result")
        #expect(re.finishReason == .cancelled && re.tokens == [5, 6] && re.decodeSteps == 1, "a refusal on the last allowed token is a cancellation")
        for result in [ra, rb, rc, rd, re] { #expect(result.cachedTokens == 0 && result.trailingText == "") }
        #expect(!scheduler.hasWork && scheduler.runningCount == 0 && scheduler.queuedCount == 0)
    }

    @Test("a limit of zero tokens runs the prompt and ends with the limit, as the session does, and a prompt that fills the slot ends after one token")
    func zeroAndFull() throws {
        let backend = ScriptedBatchBackend(slots: 2, capacity: 4, successors: [1: 2, 2: 3, 3: 4, 4: 5])
        let scheduler = try Self.scheduler(backend)
        let zero = try scheduler.submit(GenerationRequest(promptTokens: [1, 2, 3], maxNewTokens: 0))
        let full = try scheduler.submit(GenerationRequest(promptTokens: [1, 2, 3, 4], maxNewTokens: 9))
        let done = Self.drain(scheduler)
        let rz = try done[zero]!.get(), rf = try done[full]!.get()
        #expect(rz.finishReason == .length && rz.tokens.isEmpty && rz.decodeSteps == 0)
        #expect(rf.finishReason == .contextFull && rf.tokens == [5] && rf.decodeSteps == 0)
        #expect(scheduler.cachedTokens(slot: 0) == [1, 2, 3] && scheduler.cachedTokens(slot: 1) == [1, 2, 3, 4])
    }

    // MARK: Composing a step

    @Test("a step takes every decode token first, then prefill chunks in the order the requests came, in the room the budget leaves")
    func composition() throws {
        let backend = ScriptedBatchBackend(slots: 3, successors: [1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8])
        let scheduler = try Self.scheduler(backend, budget: 6, chunk: 4)
        _ = try scheduler.submit(GenerationRequest(promptTokens: Array(100..<110), maxNewTokens: 2))      // slot 0: ten tokens
        _ = try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 6))                   // slot 1: one token, then decode
        _ = try scheduler.submit(GenerationRequest(promptTokens: [50, 51, 52], maxNewTokens: 2))          // slot 2: three tokens
        _ = Self.drain(scheduler)

        let batches = backend.batches.map(shape)
        // Step 1: no decode yet. The budget of 6 gives slot 0 a chunk of 4, slot 1 its one token (which ends its prompt, so it wants
        // logits), and slot 2 the one token that is left.
        #expect(batches[0] == ["0:0", "0:1", "0:2", "0:3", "1:0*", "2:0"])
        // Step 2: slot 1's decode token comes first, then slot 0's next chunk of 4, and slot 2 gets the one token that is left.
        #expect(batches[1] == ["1:1*", "0:4", "0:5", "0:6", "0:7", "2:1"])
        // Step 3: the decode token, then the last two tokens of slot 0's prompt and the last of slot 2's.
        #expect(batches[2] == ["1:2*", "0:8", "0:9*", "2:2*"])
        #expect(backend.batches.allSatisfy { $0.count <= 6 }, "no step exceeds the budget")
        // Slot 1 decodes at every step from the second to the last of its six tokens: nothing the other requests do keeps it out.
        #expect(batches.dropFirst().prefix(5).allSatisfy { step in step.contains { $0.hasPrefix("1:") } })
    }

    @Test("a sequence that is decoding is never kept out of a step by a prefill: the budget is at least the number of slots")
    func decodeIsNeverStarved() throws {
        // Two slots, a budget of exactly two: while slot 0 decodes, slot 1 gets the one token that is left, and slot 0 is in every step.
        let backend = ScriptedBatchBackend(slots: 2, successors: Dictionary(uniqueKeysWithValues: (1..<60).map { ($0, $0 + 1) }))
        let scheduler = try Self.scheduler(backend, budget: 2, chunk: 16)
        let first = try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 12))
        let second = try scheduler.submit(GenerationRequest(promptTokens: Array(20..<30), maxNewTokens: 3))
        let done = Self.drain(scheduler)
        #expect(try done[first]!.get().tokens == Array(2...13) && done[second]!.get().tokens == [30, 31, 32])
        let steps = backend.batches.map(shape)
        let slotZero = steps.indices.filter { index in steps[index].contains { $0.hasPrefix("0:") } }
        #expect(slotZero == Array(slotZero[0]...slotZero[slotZero.count - 1]), "slot 0 is in every step from its first to its last: \(steps)")
        #expect(backend.batches.allSatisfy { $0.count <= 2 })
    }

    @Test("a budget smaller than the number of slots is refused, and so is a chunk of nothing")
    func configurationIsChecked() throws {
        let backend = ScriptedBatchBackend(slots: 4, maxBatchSize: 3)
        #expect(throws: SchedulerError.self) { try Self.scheduler(backend, budget: 8) }       // the backend takes only 3
        let wide = ScriptedBatchBackend(slots: 4)
        #expect(throws: SchedulerError.self) { try Self.scheduler(wide, budget: 3) }
        #expect(throws: SchedulerError.self) { try Self.scheduler(wide, budget: 8, chunk: 0) }
        _ = try Self.scheduler(wide, budget: 4, chunk: 1)
        #expect(throws: ModelError.self) {
            try BatchScheduler(backend: ScriptedBatchBackend(slots: 1, vocabularySize: 100), tokenizer: try ToyTokenizer.tokenizer())
        }
    }

    // MARK: Slots and the queue

    @Test("requests beyond the slots wait their turn, first come first served, and take a slot the moment one is free")
    func queueing() throws {
        let backend = ScriptedBatchBackend(slots: 2, successors: Dictionary(uniqueKeysWithValues: (1..<100).map { ($0, $0 + 1) }))
        let scheduler = try Self.scheduler(backend)
        let ids = try (0..<5).map { try scheduler.submit(GenerationRequest(promptTokens: [10 * ($0 + 1)], maxNewTokens: 2 + $0)) }
        #expect(scheduler.queuedCount == 5 && scheduler.runningCount == 0)
        var order: [RequestID] = []
        var peak = 0
        var done: [RequestID: GenerationResult] = [:]
        while scheduler.hasWork {
            for completion in scheduler.step() {
                order.append(completion.id)
                done[completion.id] = try completion.outcome.get()
            }
            peak = max(peak, scheduler.runningCount)
        }
        #expect(peak == 2, "never more running than slots, and the slots are kept full")
        #expect(order.sorted() == ids && Set(order) == Set(ids))
        // Request i generates 2 + i tokens from prompt 10 (i + 1): the shorter ones end first, and the later ones start late.
        for (index, id) in ids.enumerated() {
            let start = 10 * (index + 1)
            #expect(done[id]?.tokens == (1...(2 + index)).map { start + $0 }, "request \(index)")
        }
        #expect(order.first == ids[0], "the first to start with the fewest tokens ends first")
    }

    @Test("a new request takes the free slot whose cache shares the longest prefix with its prompt, and prefills only what follows")
    func prefixReuseAcrossSlots() throws {
        let backend = ScriptedBatchBackend(slots: 3, capacity: 32)
        let scheduler = try Self.scheduler(backend)
        // Three requests fill the three slots with different contexts. A flat model generates token 0 forever (greedy).
        let one = try scheduler.submit(GenerationRequest(promptTokens: [1, 2, 3, 4, 5, 6], maxNewTokens: 1))
        let two = try scheduler.submit(GenerationRequest(promptTokens: [9, 9, 9], maxNewTokens: 1))
        let three = try scheduler.submit(GenerationRequest(promptTokens: [7, 7], maxNewTokens: 1))
        _ = Self.drain(scheduler)
        #expect(scheduler.cachedTokens(slot: 0) == [1, 2, 3, 4, 5, 6] && scheduler.cachedTokens(slot: 1) == [9, 9, 9]
                && scheduler.cachedTokens(slot: 2) == [7, 7])
        _ = (one, two, three)

        // A prompt that continues slot 0's context goes to slot 0, though slot 1 and 2 are freer, and runs only its new tokens.
        let before = backend.batches.count
        let continued = try scheduler.submit(GenerationRequest(promptTokens: [1, 2, 3, 4, 5, 6, 70, 71], maxNewTokens: 1))
        let done = Self.drain(scheduler)
        #expect(try done[continued]!.get().cachedTokens == 6)
        #expect(backend.batches[before...].flatMap { $0 }.filter { $0.slot == 0 }.map(\.position).prefix(2) == [6, 7],
                "slot 0 runs the two new tokens, at the positions after its cache")

        // The same prompt again: never the whole of it, so one token is run again.
        let again = try scheduler.submit(GenerationRequest(promptTokens: [7, 7], maxNewTokens: 1))
        #expect(try Self.drain(scheduler)[again]!.get().cachedTokens == 1)

        // Nothing shared: the slot that has been idle the longest is taken. Slot 1 (9, 9, 9) finished before slot 2 and slot 0 were reused.
        let strange = try scheduler.submit(GenerationRequest(promptTokens: [200, 201], maxNewTokens: 1))
        #expect(try Self.drain(scheduler)[strange]!.get().cachedTokens == 0)
        #expect(scheduler.cachedTokens(slot: 1).starts(with: [200, 201]), "the longest-idle slot was the one that was overwritten")
    }

    // MARK: Cancelling and failing

    @Test("a request cancelled while it waits, or while it prefills, ends as cancelled and frees its slot; an unknown id is an error")
    func cancelling() throws {
        let backend = ScriptedBatchBackend(slots: 1, successors: Dictionary(uniqueKeysWithValues: (1..<100).map { ($0, $0 + 1) }))
        let scheduler = try Self.scheduler(backend, budget: 4, chunk: 2)
        let running = try scheduler.submit(GenerationRequest(promptTokens: Array(10..<20), maxNewTokens: 5))
        let waiting = try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 5))
        let last = try scheduler.submit(GenerationRequest(promptTokens: [30], maxNewTokens: 2))
        _ = scheduler.step()                                               // the first prefill chunk of the running one
        try scheduler.cancel(waiting)
        try scheduler.cancel(running)
        var done: [RequestID: GenerationResult] = [:]
        for completion in scheduler.step() { done[completion.id] = try completion.outcome.get() }
        #expect(done[running]?.finishReason == .cancelled && done[running]?.tokens == [])
        #expect(done[waiting]?.finishReason == .cancelled && done[waiting]?.promptTokens == 1)
        for (id, outcome) in Self.drain(scheduler) { done[id] = try outcome.get() }
        #expect(done[last]?.tokens == [31, 32] && done[last]?.finishReason == .length, "the slot of the cancelled request served the next one")
        #expect(throws: SchedulerError.unknownRequest(99)) { try scheduler.cancel(99) }
        #expect(throws: SchedulerError.unknownRequest(running)) { try scheduler.cancel(running) }
    }

    @Test("a batch that fails is retried one sequence at a time: only the sequence that cannot run fails, and the others finish as they would")
    func failureIsIsolated() throws {
        let backend = ScriptedBatchBackend(slots: 3, successors: Dictionary(uniqueKeysWithValues: (1..<100).map { ($0, $0 + 1) }))
        backend.failsOn = { $0.token == 99 }
        let scheduler = try Self.scheduler(backend)
        let good = try scheduler.submit(GenerationRequest(promptTokens: [10], maxNewTokens: 3))
        let bad = try scheduler.submit(GenerationRequest(promptTokens: [5, 99], maxNewTokens: 3))
        let alsoGood = try scheduler.submit(GenerationRequest(promptTokens: [20, 21], maxNewTokens: 3))
        let done = Self.drain(scheduler)
        #expect(throws: ScriptedBatchBackend.Failure.self) { try done[bad]!.get() }
        #expect(try done[good]!.get().tokens == [11, 12, 13] && done[alsoGood]!.get().tokens == [22, 23, 24])
        #expect(scheduler.runningCount == 0 && !scheduler.hasWork)

        // The failed request's slot is free and consistent: the next request reuses it and runs.
        backend.failsOn = nil
        let next = try scheduler.submit(GenerationRequest(promptTokens: [40], maxNewTokens: 2))
        #expect(try Self.drain(scheduler)[next]!.get().tokens == [41, 42])

        // A request that fails alone, in a batch of one, fails too (there is nothing to retry).
        backend.failsOn = { _ in true }
        let alone = try scheduler.submit(GenerationRequest(promptTokens: [50], maxNewTokens: 2))
        #expect(throws: ScriptedBatchBackend.Failure.self) { try Self.drain(scheduler)[alone]!.get() }
    }

    @Test("a request is checked when it is submitted, with the session's errors, and the scheduler is not touched by a bad one")
    func submitValidation() throws {
        let backend = ScriptedBatchBackend(slots: 1, capacity: 8)
        let scheduler = try Self.scheduler(backend)
        #expect(throws: SessionError.emptyPrompt) { try scheduler.submit(GenerationRequest(promptTokens: [], maxNewTokens: 1)) }
        #expect(throws: SessionError.invalidMaxTokens(-1)) { try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: -1)) }
        #expect(throws: SessionError.promptTooLong(tokens: 9, capacity: 8)) {
            try scheduler.submit(GenerationRequest(promptTokens: Array(0..<9), maxNewTokens: 1))
        }
        #expect(throws: ModelError.invalidToken(266, vocabularySize: 266)) {
            try scheduler.submit(GenerationRequest(promptTokens: [1, 266], maxNewTokens: 1))
        }
        #expect(throws: ModelError.invalidToken(-3, vocabularySize: 266)) {
            try scheduler.submit(GenerationRequest(promptTokens: [-3], maxNewTokens: 1))
        }
        #expect(throws: SchedulerError.cacheAblationUnsupported) {
            try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 1, usesCache: false))
        }
        #expect(throws: SamplingError.self) {
            try scheduler.submit(GenerationRequest(promptTokens: [1], maxNewTokens: 1, sampling: SamplingParams(temperature: -1)))
        }
        #expect(!scheduler.hasWork && scheduler.queuedCount == 0 && backend.batches.isEmpty)
        #expect(scheduler.step().isEmpty && backend.batches.isEmpty, "a step with no work runs nothing")
    }

    // MARK: Against the session, on real tiny models

    /// Where a request is run: the batch scheduler on a backend of `kind`, or the single-sequence session on a fresh backend of the same kind.
    enum Kind: String, CaseIterable, CustomTestStringConvertible {
        case cpu, metal
        var testDescription: String { rawValue }

        func batchBackend(_ weights: ModelWeights, capacity: Int, slots: Int, maxBatch: Int) throws -> any BatchDecoderBackend {
            switch self {
            case .cpu: return try CPUBatchModel(weights: weights, capacity: capacity, slots: slots, maxBatchSize: maxBatch)
            case .metal: return try MetalModel(weights: weights, capacity: capacity, slots: slots, maxBatch: maxBatch)
            }
        }

        /// The result of `request` through a new session on a new single-sequence backend: the oracle.
        func solo(_ file: GGUFFile, capacity: Int, _ request: GenerationRequest) throws -> GenerationResult {
            let weights = try ModelWeights(file: file)
            let tokenizer = try Tokenizer(file: file)
            switch self {
            case .cpu:
                var session = try GenerationSession(backend: try CPUModel(weights: weights, capacity: capacity), tokenizer: tokenizer)
                return try session.generate(request)
            case .metal:
                var session = try GenerationSession(backend: try MetalModel(weights: weights, capacity: capacity), tokenizer: tokenizer)
                return try session.generate(request)
            }
        }
    }

    struct Arrival {
        /// The step before which the request is submitted.
        var step: Int
        var request: GenerationRequest
        /// Cancel from the token callback after this many tokens (nil: never).
        var cancelAfter: Int?
    }

    /// Runs `arrivals` through a scheduler to the end, and returns each request's result in the order of `arrivals`, with the report
    /// of every step.
    static func run(
        _ arrivals: [Arrival], file: GGUFFile, kind: Kind, capacity: Int, slots: Int, budget: Int, chunk: Int
    ) throws -> (results: [GenerationResult], steps: [StepReport]) {
        let backend = try kind.batchBackend(try ModelWeights(file: file), capacity: capacity, slots: slots, maxBatch: max(budget, slots))
        let scheduler = try BatchScheduler(backend: backend, tokenizer: try Tokenizer(file: file),
                                           configuration: SchedulerConfiguration(maxBatchTokens: budget, prefillChunk: chunk))
        var ids: [RequestID?] = Array(repeating: nil, count: arrivals.count)
        var results: [Int: GenerationResult] = [:]
        var steps: [StepReport] = []
        var step = 0
        while scheduler.hasWork || ids.contains(where: { $0 == nil }) {
            for (index, arrival) in arrivals.enumerated() where ids[index] == nil && arrival.step <= step {
                var seen = 0
                let limit = arrival.cancelAfter
                ids[index] = try scheduler.submit(arrival.request) { _, _ in
                    seen += 1
                    return limit.map { seen < $0 } ?? true
                }
            }
            for completion in scheduler.step() {
                let index = try #require(ids.firstIndex(of: completion.id))
                results[index] = try completion.outcome.get()
            }
            if let report = scheduler.lastStep, steps.count < scheduler.stepCount { steps.append(report) }
            step += 1
            precondition(step < 10_000, "the scheduler does not finish")
        }
        return (arrivals.indices.map { results[$0]! }, steps)
    }

    /// Random requests on a vocabulary of 266 (the toy tokenizer): prompts of 1 to `maxPrompt` tokens, limits of 0 to 14, a third
    /// of them sampled, a few cancelled, arriving over the first steps.
    static func workload(seed: UInt64, count: Int, maxPrompt: Int) -> [Arrival] {
        var random = SplitMix64(seed: seed)
        return (0..<count).map { index in
            let length = 1 + Int(random.next() % UInt64(maxPrompt))
            let prompt = (0..<length).map { _ in Int(random.next() % 256) }
            let sampling: SamplingParams
            switch random.next() % 3 {
            case 0: sampling = SamplingParams(temperature: 1.3, topK: 40, seed: random.next() % 1000)
            case 1: sampling = SamplingParams(temperature: 0.8, topP: 0.9, seed: random.next() % 1000)
            default: sampling = .greedy
            }
            return Arrival(step: Int(random.next() % 8), request: GenerationRequest(promptTokens: prompt, maxNewTokens: Int(random.next() % 15), sampling: sampling),
                           cancelAfter: random.next() % 7 == 0 ? 1 + Int(random.next() % 4) : nil)
        }
    }

    /// What a request is expected to give: the session's result, cut where the callback would have cancelled it.
    static func expected(_ arrival: Arrival, file: GGUFFile, kind: Kind, capacity: Int) throws -> GenerationResult {
        guard let limit = arrival.cancelAfter else { return try kind.solo(file, capacity: capacity, arrival.request) }
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        var seen = 0
        let callback: (Int, String) -> Bool = { _, _ in seen += 1; return seen < limit }
        switch kind {
        case .cpu:
            var session = try GenerationSession(backend: try CPUModel(weights: weights, capacity: capacity), tokenizer: tokenizer)
            return try session.generate(arrival.request, onToken: callback)
        case .metal:
            var session = try GenerationSession(backend: try MetalModel(weights: weights, capacity: capacity), tokenizer: tokenizer)
            return try session.generate(arrival.request, onToken: callback)
        }
    }

    static let denseSpec = TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true)
    static let moeSpec = TinyModelSpec(blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 266, seed: 32,
                                       includeToyTokenizer: true, experts: 3, expertsUsed: 2, expertFeedForward: 12)

    static func expectSame(
        _ actual: GenerationResult, _ expected: GenerationResult, _ what: String, sourceLocation: SourceLocation = #_sourceLocation
    ) {
        #expect(actual.tokens == expected.tokens, "\(what): the tokens", sourceLocation: sourceLocation)
        #expect(actual.text == expected.text && actual.trailingText == expected.trailingText, "\(what): the text", sourceLocation: sourceLocation)
        #expect(actual.finishReason == expected.finishReason, "\(what): why it stopped (\(actual.finishReason) against \(expected.finishReason))",
                sourceLocation: sourceLocation)
        #expect(actual.promptTokens == expected.promptTokens && actual.decodeSteps == expected.decodeSteps, "\(what): the counts",
                sourceLocation: sourceLocation)
    }

    @Test("N requests served together give each the tokens, the text and the end that the session gives it alone, on every backend, with any slots, chunks and budget",
          arguments: Kind.allCases, [BatchSchedulerTests.denseSpec, BatchSchedulerTests.moeSpec])
    func concurrentEqualsSolo(_ kind: Kind, _ spec: TinyModelSpec) throws {
        let file = try TinyModel(spec).file()
        let capacity = 24                                       // prompts of up to 20 tokens and up to 14 new ones: some slots fill
        var reasons = Set<FinishReason>()
        // (slots, budget, chunk): one slot, a budget that is exactly the slots, wide ones, and chunks of one token and of many.
        for (seed, setting) in [(UInt64(1), (1, 1, 4)), (2, (2, 2, 1)), (3, (3, 5, 4)), (4, (4, 32, 64)), (5, (6, 9, 3)), (6, (2, 40, 16))] {
            let arrivals = Self.workload(seed: seed, count: 9, maxPrompt: 20)
            let (slots, budget, chunk) = setting
            let run = try Self.run(arrivals, file: file, kind: kind, capacity: capacity, slots: slots, budget: budget, chunk: chunk)
            for (index, arrival) in arrivals.enumerated() {
                let expected = try Self.expected(arrival, file: file, kind: kind, capacity: capacity)
                Self.expectSame(run.results[index], expected, "seed \(seed), \(slots) slots, budget \(budget), chunk \(chunk), request \(index)")
                reasons.insert(run.results[index].finishReason)
                #expect(run.results[index].cachedTokens <= max(0, arrival.request.promptTokens.count - 1))
            }
            #expect(run.steps.allSatisfy { $0.tokens <= budget && $0.tokens >= 1 }, "no step exceeds the budget")
        }
        #expect(reasons.isSuperset(of: [.length, .cancelled, .contextFull]), "the workloads end in more than one way: \(reasons)")
    }

    @Test("requests that arrive while others are decoding, and a long prompt that prefills in chunks beside them, change nobody's tokens",
          arguments: Kind.allCases)
    func continuousBatching(_ kind: Kind) throws {
        let file = try TinyModel(Self.denseSpec).file()
        let capacity = 64
        let long = (0..<40).map { ($0 * 7 + 3) % 256 }
        let arrivals = [
            Arrival(step: 0, request: GenerationRequest(promptTokens: [72, 105], maxNewTokens: 30), cancelAfter: nil),
            Arrival(step: 0, request: GenerationRequest(promptTokens: [65, 66, 67], maxNewTokens: 25), cancelAfter: nil),
            Arrival(step: 4, request: GenerationRequest(promptTokens: long, maxNewTokens: 8), cancelAfter: nil),
            Arrival(step: 9, request: GenerationRequest(promptTokens: [90], maxNewTokens: 6,
                                                        sampling: SamplingParams(temperature: 1, topK: 30, seed: 5)), cancelAfter: nil),
        ]
        let run = try Self.run(arrivals, file: file, kind: kind, capacity: capacity, slots: 3, budget: 8, chunk: 5)
        for (index, arrival) in arrivals.enumerated() {
            Self.expectSame(run.results[index], try Self.expected(arrival, file: file, kind: kind, capacity: capacity), "request \(index)")
        }
        // The long prompt (40 tokens, chunks of 5) took several steps, and the two that were decoding were in every one of them.
        let mixed = run.steps.filter { $0.prefillTokens > 0 && $0.decodeTokens > 0 }
        #expect(mixed.count >= 4, "prefill chunks and decode tokens shared steps: \(run.steps)")
        #expect(run.steps.contains { $0.sequences >= 3 })
    }

    @Test("a request that continues what a slot holds reuses it across requests, and the answer is the session's, which reuses its own cache the same way",
          arguments: Kind.allCases)
    func reuseGivesTheSessionsAnswers(_ kind: Kind) throws {
        let file = try TinyModel(Self.denseSpec).file()
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let backend = try kind.batchBackend(weights, capacity: 64, slots: 2, maxBatch: 8)
        let scheduler = try BatchScheduler(backend: backend, tokenizer: tokenizer, configuration: SchedulerConfiguration(maxBatchTokens: 8, prefillChunk: 4))
        let base = (0..<20).map { ($0 * 11 + 1) % 256 }
        let requests = [
            GenerationRequest(promptTokens: base, maxNewTokens: 6),
            GenerationRequest(promptTokens: [200, 201, 202], maxNewTokens: 4),
            GenerationRequest(promptTokens: base + [33, 34, 35], maxNewTokens: 6),
            GenerationRequest(promptTokens: Array(base.prefix(12)) + [250], maxNewTokens: 5),
        ]
        var results: [GenerationResult] = []
        for request in requests {                                                  // one at a time, so that every slot is free to be chosen
            let id = try scheduler.submit(request)
            var found: GenerationResult?
            while scheduler.hasWork {
                for completion in scheduler.step() where completion.id == id { found = try completion.outcome.get() }
            }
            results.append(try #require(found))
        }
        // The same four requests through one session, which keeps one cache across them.
        var sessionResults: [GenerationResult] = []
        switch kind {
        case .cpu:
            var session = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 64), tokenizer: tokenizer)
            for request in requests { sessionResults.append(try session.generate(request)) }
        case .metal:
            var session = try GenerationSession(backend: try MetalModel(weights: weights, capacity: 64), tokenizer: tokenizer)
            for request in requests { sessionResults.append(try session.generate(request)) }
        }
        for index in requests.indices { Self.expectSame(results[index], sessionResults[index], "request \(index)") }
        // The third request continued the first one's slot (20 cached of 23); the fourth shared 12 tokens with one of the contexts.
        #expect(results[2].cachedTokens >= 20 && results[3].cachedTokens == 12, "reuse: \(results.map(\.cachedTokens))")
    }

    @Test("a request whose own data makes the model fail ends with that error, and the requests beside it finish exactly as they would alone")
    func aFailingRequestDoesNotTakeOthersDown() throws {
        // A mixture of experts on the CPU is the one model whose step can fail on its data: a NaN in the embedding row of token 5 makes
        // the router's logits non-finite, which is a typed error. Only a request that has token 5 in it can fail.
        let spec = TinyModelSpec(blocks: 1, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 266, seed: 31,
                                 includeToyTokenizer: true, experts: 2, expertsUsed: 1, expertFeedForward: 12)
        let file = try TinyModel(spec).file { builder in
            builder.editTensor("token_embd.weight") { tensor in
                let nan = Float.nan.bitPattern
                let offset = 5 * spec.embedding * MemoryLayout<Float>.stride
                tensor.data?.replaceSubrange(offset..<offset + 4, with: (0..<4).map { UInt8(truncatingIfNeeded: nan >> (8 * UInt32($0))) })
            }
        }
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let scheduler = try BatchScheduler(
            backend: try CPUBatchModel(weights: weights, capacity: 32, slots: 3, maxBatchSize: 16), tokenizer: tokenizer,
            configuration: SchedulerConfiguration(maxBatchTokens: 16, prefillChunk: 4))
        let healthy = [GenerationRequest(promptTokens: [72, 105], maxNewTokens: 6), GenerationRequest(promptTokens: [65, 66, 67], maxNewTokens: 5)]
        let ids = [try scheduler.submit(healthy[0]), try scheduler.submit(GenerationRequest(promptTokens: [9, 5, 9], maxNewTokens: 4)),
                   try scheduler.submit(healthy[1])]
        let done = Self.drain(scheduler)
        #expect(throws: FormatError.nonFinite(what: "the router logits")) { try done[ids[1]]!.get() }
        for (index, request) in zip([0, 2], healthy) {
            var alone = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 32), tokenizer: tokenizer)
            let expected = try alone.generate(request)
            Self.expectSame(try done[ids[index]]!.get(), expected, "healthy request \(index)")
        }
    }
}
