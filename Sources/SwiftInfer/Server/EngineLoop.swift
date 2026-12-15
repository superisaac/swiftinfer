// EngineLoop and Ticket: the thread that owns the scheduler, and the mailbox of one request (M13; plan 7.11 and 7.12, decisions D13
// and D19; course P045).
//
// `BatchScheduler` is single-threaded, and one `step()` is one forward pass for every running request. The server has a thread per
// connection, so the two meet at a mailbox:
//
//     connection thread                        engine thread
//     -----------------                        -------------
//     submit(request) --- inbox -------------> scheduler.submit
//                                              loop: scheduler.step()     one forward pass for all running requests
//     collect() <------ ticket --------------- each token, as it is sampled (the callback only appends)
//     collect() <------ ticket --------------- the end of the request
//     cancel(ticket) --- inbox --------------> scheduler.cancel
//
// The engine thread does model work and nothing else. It never waits for a socket, so a client that reads slowly or not at all costs
// its own connection thread and nothing more: the tokens it has not read wait in its ticket, bounded by the request's token limit.
// Everything that touches a socket (stop strings, SSE frames) runs on the connection thread that owns the request.
//
// The engine runs ahead of its reader by design: when a reader decides to stop, the engine may already have sampled a few more tokens.
// They are discarded by the reader (`EngineHost.generate` cuts the result at the last token it consumed), and `cancel` ends the request
// at the start of the next step.

import Foundation

/// The mailbox of one request. The engine thread appends the pieces and the end; the connection thread that owns the request collects them.
final class Ticket: @unchecked Sendable {
    struct Piece: Sendable {
        let token: Int
        let text: String
    }

    private let condition = NSCondition()
    private var pieces: [Piece] = []
    private var outcome: Result<GenerationResult, any Error>?
    /// The scheduler's id for the request: set when the engine thread has submitted it, and read only there.
    var id: RequestID?

    /// Engine thread: a token was sampled and this is the text that completed it.
    func push(_ piece: Piece) {
        condition.lock()
        pieces.append(piece)
        condition.signal()
        condition.unlock()
    }

    /// Engine thread: the request ended. Its pieces were all pushed before this, by the same thread, so a reader that sees the outcome
    /// also sees every piece. A second call changes nothing.
    func finish(_ outcome: Result<GenerationResult, any Error>) {
        condition.lock()
        if self.outcome == nil { self.outcome = outcome }
        condition.broadcast()
        condition.unlock()
    }

    /// Connection thread: waits until there is something new, and takes it. When `outcome` is not nil the request has ended, and
    /// `pieces` are all that was left of it.
    func collect() -> (pieces: [Piece], outcome: Result<GenerationResult, any Error>?) {
        condition.lock()
        defer { condition.unlock() }
        while pieces.isEmpty && outcome == nil { condition.wait() }
        let taken = pieces
        pieces.removeAll()
        return (taken, outcome)
    }
}

/// What the engine has done so far, for the logs, the benchmark and the tests.
public struct EngineStatistics: Equatable, Sendable {
    /// Requests the engine has received, whether or not they have started.
    public var submitted = 0
    /// Forward passes run, and tokens run through the model in them.
    public var steps = 0
    public var tokens = 0
    /// The most sequences, and the most tokens, that one forward pass held. More than one sequence is batching.
    public var peakSequences = 0
    public var peakTokens = 0
    /// Requests that are waiting for a slot, and requests that hold one, as of the last step.
    public var queued = 0
    public var running = 0

    public init() {}
}

final class EngineLoop: @unchecked Sendable {
    private enum Message {
        case submit(GenerationRequest, Ticket)
        case cancel(Ticket)
    }

    private let condition = NSCondition()
    // Guarded by `condition`.
    private var inbox: [Message] = []
    private var stopping = false
    private var exited = false
    private var published = EngineStatistics()
    /// The scheduler between `init` and the moment the engine thread takes it. From then on the thread's own local is the only reference
    /// to it (and so to the model), which is how `stop` can promise that the model is released when it returns.
    private var handoff: BatchScheduler?

    init(scheduler: BatchScheduler) {
        handoff = scheduler
        let thread = Thread { [self] in run() }
        thread.name = "swiftinfer.engine"
        thread.stackSize = 8 << 20                      // what the main thread has, which is where the model ran before M13
        thread.start()
    }

    var statistics: EngineStatistics {
        condition.lock()
        defer { condition.unlock() }
        return published
    }

    // MARK: Any thread

    /// Queues a request for the engine thread. The ticket gets its pieces and its end; a request that the scheduler refuses ends at once
    /// with that error.
    func submit(_ request: GenerationRequest) -> Ticket {
        let ticket = Ticket()
        post(.submit(request, ticket))
        return ticket
    }

    /// Asks the engine to end the request at its next step. It ends with `.cancelled` and what it had produced. Harmless if the request has
    /// already ended.
    func cancel(_ ticket: Ticket) {
        post(.cancel(ticket))
    }

    /// Ends the thread and waits for it, so that the scheduler, and the model under it, are released when this returns. Requests still
    /// running end with `EngineHostError.shutDown`.
    func stop() {
        condition.lock()
        stopping = true
        condition.broadcast()
        while !exited { condition.wait() }
        condition.unlock()
    }

    private func post(_ message: Message) {
        condition.lock()
        if stopping {
            condition.unlock()
            if case .submit(_, let ticket) = message { ticket.finish(.failure(EngineHostError.shutDown)) }
            return
        }
        if case .submit = message { published.submitted += 1 }
        inbox.append(message)
        condition.signal()
        condition.unlock()
    }

    // MARK: Engine thread

    private func run() {
        // Everything the thread owns is a local of this block: it is gone before `exited` is set.
        do {
            let scheduler = takeScheduler()
            var tickets: [RequestID: Ticket] = [:]            // the requests the scheduler knows, by its id
            while let messages = nextMessages(idle: !scheduler.hasWork) {
                for message in messages { apply(message, to: scheduler, tickets: &tickets) }
                guard scheduler.hasWork else { continue }
                let completions = scheduler.step()
                // The statistics are published before any request is told that it has ended, so a caller that has its result also sees
                // the pass that produced it.
                publish(scheduler)
                for completion in completions { tickets.removeValue(forKey: completion.id)?.finish(completion.outcome) }
            }
            abandon(tickets)
        }
        condition.lock()
        exited = true
        condition.broadcast()
        condition.unlock()
    }

    private func takeScheduler() -> BatchScheduler {
        condition.lock()
        defer { condition.unlock() }
        defer { handoff = nil }
        return handoff!
    }

    /// Sleeps until there is a message, or returns at once when `idle` is false (the scheduler has work). nil: the engine was told to stop.
    private func nextMessages(idle: Bool) -> [Message]? {
        condition.lock()
        defer { condition.unlock() }
        while inbox.isEmpty && !stopping && idle { condition.wait() }
        if stopping { return nil }
        let taken = inbox
        inbox.removeAll()
        return taken
    }

    private func apply(_ message: Message, to scheduler: BatchScheduler, tickets: inout [RequestID: Ticket]) {
        switch message {
        case .submit(let request, let ticket):
            do {
                // The callback runs inside `step()`, on this thread: it hands the piece over and goes on. Whether the reader still
                // wants more is the reader's business, and reaches the scheduler as a cancellation.
                let id = try scheduler.submit(request) { token, text in
                    ticket.push(Ticket.Piece(token: token, text: text))
                    return true
                }
                ticket.id = id
                tickets[id] = ticket
            } catch {
                ticket.finish(.failure(error))
            }
        case .cancel(let ticket):
            // A ticket that is not in the table has ended already (or was refused): there is nothing to cancel.
            guard let id = ticket.id, tickets[id] === ticket else { return }
            try? scheduler.cancel(id)
        }
    }

    private func publish(_ scheduler: BatchScheduler) {
        condition.lock()
        published.steps = scheduler.stepCount
        published.tokens = scheduler.tokensProcessed
        if let step = scheduler.lastStep {
            published.peakSequences = max(published.peakSequences, step.sequences)
            published.peakTokens = max(published.peakTokens, step.tokens)
        }
        published.queued = scheduler.queuedCount
        published.running = scheduler.runningCount
        condition.unlock()
    }

    /// The thread is ending: nobody may be left waiting for an answer that will not come.
    private func abandon(_ tickets: [RequestID: Ticket]) {
        condition.lock()
        let leftover = inbox
        inbox.removeAll()
        condition.unlock()
        for message in leftover {
            if case .submit(_, let ticket) = message { ticket.finish(.failure(EngineHostError.shutDown)) }
        }
        for ticket in tickets.values { ticket.finish(.failure(EngineHostError.shutDown)) }
    }
}
