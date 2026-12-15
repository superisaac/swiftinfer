// Test support for M13: threads. The engine host and the server are tested with callers that really are on different threads, and a
// deadlock in the code under test must fail a test, not hang the suite.

import Foundation

/// A value shared between threads.
final class Locked<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value
    init(_ value: Value) { self.value = value }
    func with<Result>(_ body: (inout Value) -> Result) -> Result {
        lock.lock()
        defer { lock.unlock() }
        return body(&value)
    }
    var current: Value { with { $0 } }
}

/// A body that runs on a thread of its own, like a connection. Waiting for it has a limit, so that a deadlock in the code under test
/// fails the test instead of hanging the suite (the stuck thread is left behind).
final class Worker<Value: Sendable>: @unchecked Sendable {
    private let finished = DispatchSemaphore(value: 0)
    private var outcome: Result<Value, any Error>?

    init(_ body: @escaping @Sendable () throws -> Value) {
        let thread = Thread { [self] in
            outcome = Result { try body() }
            finished.signal()
        }
        thread.stackSize = 4 << 20
        thread.start()
    }

    /// nil if the body has not finished within `seconds`.
    func outcome(within seconds: Double = 60) -> Result<Value, any Error>? {
        guard finished.wait(timeout: .now() + seconds) == .success else { return nil }
        finished.signal()                                   // a second look must not wait again
        return outcome
    }
}

/// Polls `condition` until it holds or `seconds` pass. The engine publishes its counters from its own thread, so a test cannot read them
/// at a chosen moment, only wait for them.
func waitUntil(_ seconds: Double = 30, _ condition: () -> Bool) -> Bool {
    let deadline = Date().addingTimeInterval(seconds)
    while !condition() {
        if Date() > deadline { return false }
        Thread.sleep(forTimeInterval: 0.001)
    }
    return true
}
