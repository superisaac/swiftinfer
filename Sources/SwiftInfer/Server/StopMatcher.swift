// Stop strings without splitting one across streamed pieces (plan 7.11 and R18).
//
// A token can end in the middle of a stop string ("\n\n" arriving as "\n" then "\n"), so the matcher holds back the longest tail
// of the pending text that could still grow into a stop. When a stop completes, the text before it is emitted and the generation
// is cancelled; the stop itself is never sent. At the end (EOS, length limit, cancellation) `finish()` releases what is held.
//
// The matcher works on Characters, which is safe because the streaming decoder (7.3) never emits half a UTF-8 sequence.

import Foundation

public struct StopMatcher: Sendable {
    public let stops: [String]
    private var pending = ""
    public private(set) var matched = false

    public init(_ stops: [String]) {
        // An empty stop would match everywhere; the API refuses it, and the matcher drops it defensively.
        self.stops = stops.filter { !$0.isEmpty }
    }

    /// Adds text and returns what is safe to send and whether a stop has been reached.
    public mutating func append(_ text: String) -> (text: String, stopped: Bool) {
        guard !matched else { return ("", true) }
        pending += text
        if let hit = earliestStop() {
            let prefix = String(pending[..<hit.index])
            pending = ""
            matched = true
            return (prefix, true)
        }
        let held = heldBackCount()
        guard held > 0 else {
            let emitted = pending
            pending = ""
            return (emitted, false)
        }
        guard held < pending.count else { return ("", false) }
        let cut = pending.index(pending.endIndex, offsetBy: -held)
        let emitted = String(pending[..<cut])
        pending = String(pending[cut...])
        return (emitted, false)
    }

    /// Everything still held when generation stops; the stop string itself and anything after it are dropped.
    public mutating func finish() -> String {
        defer { pending = "" }
        return matched ? "" : pending
    }

    private func earliestStop() -> (index: String.Index, stop: String)? {
        var best: (String.Index, String)?
        for stop in stops {
            guard let range = pending.range(of: stop) else { continue }
            if let current = best {
                if range.lowerBound < current.0 { best = (range.lowerBound, stop) }
            } else {
                best = (range.lowerBound, stop)
            }
        }
        return best
    }

    /// The number of trailing characters that are a prefix of some stop string (the longest one).
    private func heldBackCount() -> Int {
        let maximum = stops.map(\.count).max() ?? 0
        guard maximum > 1 else { return 0 }
        for length in stride(from: min(maximum - 1, pending.count), through: 1, by: -1) {
            let suffix = String(pending.suffix(length))
            if stops.contains(where: { $0.hasPrefix(suffix) && $0 != suffix }) { return length }
        }
        return 0
    }
}
