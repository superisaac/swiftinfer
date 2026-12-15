// BatchScheduler: continuous batching (M13; plan 7.12, decision D19; course P045).
//
// `GenerationSession` runs one request at a time: it prefills the prompt token by token, then decodes. Each decoded token reads every
// weight of the model for one token's worth of arithmetic, so a GPU that could serve several sequences for the price of one sits
// mostly idle. The scheduler serves several sequences at once. It owns no model code: it keeps a list of requests, hands the
// backend one *batch* of tokens per step (`BatchDecoderBackend.stepBatch`), and turns the logits that come back into tokens, text and
// finished results, request by request, with the same rules as the session.
//
// One `step()` is one forward pass:
//
//     1. admit     queued requests take free slots, first come first served. A slot keeps the tokens its last sequence left in the
//                  cache, so the free slot that shares the longest prefix with the new prompt is chosen, and only what follows that
//                  prefix is prefilled (the session's prefix reuse, across slots).
//     2. compose   every sequence that is decoding contributes its one token; the room that is left in the token budget goes to the
//                  sequences that are prefilling, in the order they came, in chunks of at most `prefillChunk` tokens. Decode comes
//                  first, so a long prompt never stalls the sequences that are already answering, and the budget is at least the
//                  number of slots, so every decoding sequence advances at every step.
//     3. run       one `stepBatch` call. If the whole batch fails, each sequence is retried alone, so that the one that cannot run
//                  fails and the others go on (the backend leaves every slot as it was when a batch fails).
//     4. consume   the sequences that have logits sample a token: end of sequence, token limit, full slot and cancellation end a
//                  sequence exactly where `GenerationSession.generate` ends it; any other token is fed back at the next step.
//
// Each sequence has its own sampler (seeded by its request) and its own streaming decoder, and the logits of a sequence do not
// depend on what else was in the batch (the contract of `BatchDecoderBackend`), so a request gives the tokens and the text that it
// would give alone. The scheduler is not thread-safe: one thread calls `submit`, `cancel` and `step`. The server's engine thread
// does (`EngineHost`).

import Foundation

public typealias RequestID = Int

public struct SchedulerConfiguration: Equatable, Sendable {
    /// The most tokens one forward pass takes: the decode tokens of the running sequences, and prefill chunks in the room that is left.
    /// At least the number of slots. The backend's own maximum caps it.
    public var maxBatchTokens: Int
    /// The most prompt tokens of one sequence in one forward pass. A smaller chunk lets other sequences' decode tokens share more of the
    /// steps of a long prefill; a larger one finishes the prefill in fewer steps.
    public var prefillChunk: Int

    public init(maxBatchTokens: Int = 32, prefillChunk: Int = 16) {
        self.maxBatchTokens = maxBatchTokens
        self.prefillChunk = prefillChunk
    }
}

public enum SchedulerError: Error, Equatable, CustomStringConvertible {
    case invalidConfiguration(String)
    /// `GenerationRequest.usesCache == false` recomputes the whole prefix for every token: the ablation of the single-sequence
    /// session, which a scheduler that shares passes between sequences cannot run.
    case cacheAblationUnsupported
    case unknownRequest(RequestID)

    public var description: String {
        switch self {
        case .invalidConfiguration(let reason): return "invalid scheduler configuration: \(reason)"
        case .cacheAblationUnsupported: return "the scheduler always uses the KV cache: a request cannot turn it off (the ablation is a single-sequence experiment)"
        case .unknownRequest(let id): return "request \(id) is not queued or running"
        }
    }
}

/// How one forward pass was composed, for the logs, the benchmark and the tests.
public struct StepReport: Equatable, Sendable {
    /// Tokens in the pass: `decodeTokens + prefillTokens`.
    public let tokens: Int
    public let decodeTokens: Int
    public let prefillTokens: Int
    /// How many sequences had at least one token in the pass.
    public let sequences: Int
    /// Wall time of the `stepBatch` call (a retry after a failure included).
    public let seconds: Double
}

/// A request that has ended, with its result or the error that ended it.
public struct Completion: Sendable {
    public let id: RequestID
    public let outcome: Result<GenerationResult, any Error>
}

public final class BatchScheduler {
    public let backend: any BatchDecoderBackend
    public let tokenizer: Tokenizer
    public let configuration: SchedulerConfiguration

    /// A request, from the queue to its end.
    private final class Job {
        enum Phase {
            /// Prompt tokens before `next` are in the slot's cache.
            case prefilling(next: Int)
            /// The token that was sampled and now has to be fed back at the slot's next position.
            case decoding(pending: Int)
        }

        let id: RequestID
        let request: GenerationRequest
        let onToken: (Int, String) -> Bool
        var sampler: Sampler
        var decoder: StreamingDecoder
        var slot = -1
        var phase = Phase.prefilling(next: 0)
        var tokens: [Int] = []
        var text = ""
        var reused = 0
        var decodeSteps = 0
        var cancelRequested = false
        let submitted: ContinuousClock.Instant
        var admitted: ContinuousClock.Instant?
        var firstToken: ContinuousClock.Instant?

        init(id: RequestID, request: GenerationRequest, onToken: @escaping (Int, String) -> Bool, sampler: Sampler,
             decoder: StreamingDecoder, now: ContinuousClock.Instant) {
            self.id = id
            self.request = request
            self.onToken = onToken
            self.sampler = sampler
            self.decoder = decoder
            self.submitted = now
        }
    }

    private struct Slot {
        /// The token IDs whose keys and values the slot holds, in order. After a sequence ends they stay, for the next one to reuse.
        var tokens: [Int] = []
        var owner: Job?
        /// Which release of a slot this was, so that the longest-idle slot goes first when no prefix helps.
        var released = 0
    }

    private var slots: [Slot]
    private var queue: [Job] = []
    private var nextID = 0
    private var releases = 0
    private let clock = ContinuousClock()

    /// Forward passes run so far, and tokens run through the model in them.
    public private(set) var stepCount = 0
    public private(set) var tokensProcessed = 0
    public private(set) var lastStep: StepReport?

    public init(backend: any BatchDecoderBackend, tokenizer: Tokenizer, configuration: SchedulerConfiguration = SchedulerConfiguration()) throws {
        guard tokenizer.vocabulary.count == backend.vocabularySize else {
            throw ModelError.vocabularyMismatch(tokenizer: tokenizer.vocabulary.count, embedding: backend.vocabularySize)
        }
        guard configuration.prefillChunk >= 1 else {
            throw SchedulerError.invalidConfiguration("the prefill chunk is \(configuration.prefillChunk), but it must be at least 1")
        }
        let budget = min(configuration.maxBatchTokens, backend.maxBatchSize)
        guard budget >= backend.slotCount else {
            throw SchedulerError.invalidConfiguration(
                "the batch holds at most \(budget) tokens (the setting is \(configuration.maxBatchTokens), the backend takes \(backend.maxBatchSize)), "
                + "but there are \(backend.slotCount) slots: every running sequence must be able to advance in every step")
        }
        self.backend = backend
        self.tokenizer = tokenizer
        self.configuration = configuration
        slots = [Slot](repeating: Slot(), count: backend.slotCount)
    }

    // MARK: Requests

    /// Queues a request. It is validated now, with the session's rules; the callback sees each generated token with the text that
    /// token completed, on the thread that calls `step`, and returns false to stop (the result is then `.cancelled`).
    @discardableResult
    public func submit(_ request: GenerationRequest, onToken: @escaping (_ token: Int, _ text: String) -> Bool = { _, _ in true }) throws -> RequestID {
        guard request.maxNewTokens >= 0 else { throw SessionError.invalidMaxTokens(request.maxNewTokens) }
        guard !request.promptTokens.isEmpty else { throw SessionError.emptyPrompt }
        guard request.promptTokens.count <= backend.capacity else {
            throw SessionError.promptTooLong(tokens: request.promptTokens.count, capacity: backend.capacity)
        }
        guard request.usesCache else { throw SchedulerError.cacheAblationUnsupported }
        for token in request.promptTokens where !(0..<backend.vocabularySize).contains(token) {
            throw ModelError.invalidToken(token, vocabularySize: backend.vocabularySize)
        }
        let sampler = try Sampler(request.sampling)
        let id = nextID
        nextID += 1
        queue.append(Job(id: id, request: request, onToken: onToken, sampler: sampler,
                         decoder: tokenizer.makeStreamingDecoder(renderSpecial: request.renderSpecial), now: clock.now))
        return id
    }

    /// Ends a request at the start of the next `step`, with whatever it has produced: `.cancelled`. A request that has already ended
    /// is an error, because its result was already delivered.
    public func cancel(_ id: RequestID) throws {
        if let job = queue.first(where: { $0.id == id }) ?? slots.compactMap(\.owner).first(where: { $0.id == id }) {
            job.cancelRequested = true
        } else {
            throw SchedulerError.unknownRequest(id)
        }
    }

    /// Whether `step` has anything to do.
    public var hasWork: Bool { !queue.isEmpty || slots.contains { $0.owner != nil } }
    public var queuedCount: Int { queue.count }
    public var runningCount: Int { slots.filter { $0.owner != nil }.count }
    /// The token IDs slot `slot` holds now (a running sequence's, or the last one's, kept for reuse).
    public func cachedTokens(slot: Int) -> [Int] { slots[slot].tokens }

    // MARK: One step

    /// Runs one forward pass over every running sequence and returns the requests that ended in it. Returns an empty list, and runs
    /// nothing, when there is no work.
    public func step() -> [Completion] {
        var completions: [Completion] = []
        finishCancelled(&completions)
        admit(&completions)
        let running = slots.compactMap(\.owner).sorted { $0.id < $1.id }
        guard !running.isEmpty else { return completions }

        // Compose: decode tokens first, then prefill chunks in order of arrival, under the token budget.
        struct Span {
            let job: Job
            var items: [BatchItem]
            /// The prompt tokens a prefill span consumes; nil for a decode span.
            let prefill: Range<Int>?
            var wantsRow: Bool { items.contains { $0.wantsLogits } }
        }
        var spans: [Span] = []
        var budget = min(configuration.maxBatchTokens, backend.maxBatchSize)
        for job in running {
            guard case .decoding(let pending) = job.phase else { continue }
            let position = slots[job.slot].tokens.count
            spans.append(Span(job: job, items: [BatchItem(slot: job.slot, token: pending, position: position)], prefill: nil))
            budget -= 1
        }
        for job in running {
            guard case .prefilling(let next) = job.phase, budget > 0 else { continue }
            let prompt = job.request.promptTokens
            let count = min(configuration.prefillChunk, prompt.count - next, budget)
            let items = (next..<next + count).map {
                BatchItem(slot: job.slot, token: prompt[$0], position: $0, wantsLogits: $0 == prompt.count - 1)
            }
            spans.append(Span(job: job, items: items, prefill: next..<next + count))
            budget -= count
        }

        // Run. A batch that fails is retried one sequence at a time, so that only the sequence that cannot run is lost.
        let start = clock.now
        var rows: [RequestID: [Float]] = [:]
        var failed: [(job: Job, error: any Error)] = []
        let all = spans.flatMap(\.items)
        do {
            let result = try backend.stepBatch(all)
            var index = 0
            for span in spans where span.wantsRow {
                rows[span.job.id] = result[index]
                index += 1
            }
        } catch where spans.count > 1 {
            for span in spans {
                do {
                    let result = try backend.stepBatch(span.items)
                    if span.wantsRow { rows[span.job.id] = result[0] }
                } catch {
                    failed.append((span.job, error))
                }
            }
        } catch {
            failed.append((spans[0].job, error))
        }
        let seconds = Double((clock.now - start).components.seconds) + Double((clock.now - start).components.attoseconds) / 1e18
        let failedIDs = Set(failed.map(\.job.id))
        spans = spans.filter { !failedIDs.contains($0.job.id) }
        for (job, error) in failed { end(job, with: .failure(error), &completions) }

        let decodeTokens = spans.filter { $0.prefill == nil }.reduce(0) { $0 + $1.items.count }
        let prefillTokens = spans.filter { $0.prefill != nil }.reduce(0) { $0 + $1.items.count }
        stepCount += 1
        tokensProcessed += decodeTokens + prefillTokens
        lastStep = StepReport(tokens: decodeTokens + prefillTokens, decodeTokens: decodeTokens, prefillTokens: prefillTokens,
                              sequences: spans.count, seconds: seconds)

        // Consume: the cache of every sequence that ran has grown by the tokens it contributed.
        for span in spans {
            let job = span.job
            slots[job.slot].tokens += span.items.map(\.token)
            if let range = span.prefill {
                job.phase = .prefilling(next: range.upperBound)
            } else {
                job.decodeSteps += 1
            }
            guard let logits = rows[job.id] else { continue }               // a prefill chunk that does not end the prompt
            if job.firstToken == nil { job.firstToken = clock.now }
            sampleNext(job, logits: logits, &completions)
        }
        return completions
    }

    // MARK: Admission

    private func admit(_ completions: inout [Completion]) {
        while let job = queue.first, let slot = chooseSlot(for: job.request.promptTokens) {
            queue.removeFirst()
            let prompt = job.request.promptTokens
            // The prefix to keep: never the whole prompt, so that the last prompt token runs and its logits exist (plan 7.9). The
            // slot's record and the backend must agree about what the cache holds; if they do not, trust the shorter.
            var keep = Self.commonPrefixLength(slots[slot].tokens, prompt)
            if keep == prompt.count { keep = max(0, prompt.count - 1) }
            do {
                keep = min(keep, try backend.cachedLength(slot: slot))
                try backend.truncateCache(slot: slot, to: keep)
            } catch {
                completions.append(Completion(id: job.id, outcome: .failure(error)))
                continue
            }
            slots[slot].tokens.removeSubrange(keep...)
            slots[slot].owner = job
            job.slot = slot
            job.reused = keep
            job.phase = .prefilling(next: keep)
            job.admitted = clock.now
        }
    }

    /// The free slot whose cache shares the longest prefix with `prompt` (the longest-idle one if none does), or nil if none is free.
    private func chooseSlot(for prompt: [Int]) -> Int? {
        var best: (slot: Int, prefix: Int, released: Int)?
        for (index, slot) in slots.enumerated() where slot.owner == nil {
            let prefix = Self.commonPrefixLength(slot.tokens, prompt)
            if let current = best, (prefix, -slot.released) <= (current.prefix, -current.released) { continue }
            best = (index, prefix, slot.released)
        }
        return best?.slot
    }

    // MARK: Ending a request

    private func finishCancelled(_ completions: inout [Completion]) {
        for job in queue where job.cancelRequested {
            queue.removeAll { $0 === job }
            completions.append(Completion(id: job.id, outcome: .success(result(of: job, .cancelled))))
        }
        for job in slots.compactMap(\.owner) where job.cancelRequested {
            end(job, with: .success(result(of: job, .cancelled)), &completions)
        }
    }

    /// One turn of the session's decode loop for a sequence that has logits: sample, and either end the sequence or queue the token
    /// to be fed back.
    private func sampleNext(_ job: Job, logits: [Float], _ completions: inout [Completion]) {
        do {
            guard job.tokens.count < job.request.maxNewTokens else { return end(job, .length, &completions) }
            let token = try job.sampler.sample(logits)
            if token == tokenizer.vocabulary.eosID { return end(job, .eos, &completions) }
            job.tokens.append(token)
            let piece = try job.decoder.append(token)
            job.text += piece
            if !job.onToken(token, piece) { return end(job, .cancelled, &completions) }
            if job.tokens.count == job.request.maxNewTokens { return end(job, .length, &completions) }
            if slots[job.slot].tokens.count >= backend.capacity { return end(job, .contextFull, &completions) }
            job.phase = .decoding(pending: token)
        } catch {
            end(job, with: .failure(error), &completions)
        }
    }

    private func end(_ job: Job, _ reason: FinishReason, _ completions: inout [Completion]) {
        end(job, with: .success(result(of: job, reason)), &completions)
    }

    private func end(_ job: Job, with outcome: Result<GenerationResult, any Error>, _ completions: inout [Completion]) {
        if job.slot >= 0, slots[job.slot].owner === job {
            releases += 1
            slots[job.slot].owner = nil
            slots[job.slot].released = releases
        }
        completions.append(Completion(id: job.id, outcome: outcome))
    }

    private func result(of job: Job, _ reason: FinishReason) -> GenerationResult {
        let now = clock.now
        let trailing = job.decoder.finish()
        let admitted = job.admitted ?? now
        let first = job.firstToken ?? now
        return GenerationResult(
            finishReason: reason, promptTokens: job.request.promptTokens.count, cachedTokens: job.reused, tokens: job.tokens,
            text: job.text + trailing, trailingText: trailing, prefillSeconds: Self.seconds(first - admitted),
            decodeSeconds: Self.seconds(now - first), decodeSteps: job.decodeSteps)
    }

    static func commonPrefixLength(_ first: [Int], _ second: [Int]) -> Int {
        var length = 0
        while length < first.count, length < second.count, first[length] == second[length] { length += 1 }
        return length
    }

    private static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}
