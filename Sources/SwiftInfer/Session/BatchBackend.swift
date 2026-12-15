// BatchDecoderBackend: what a batch scheduler needs from a model (M13; plan 7.12, decision D18; course P045).
//
// `DecoderBackend` runs one token of one sequence. A batch backend runs a list of tokens in ONE forward pass, and the tokens may
// belong to different sequences, which is what makes decoding several requests cheaper than decoding them one after another: a
// decode step reads every weight once whatever it is used for, so a pass that serves eight sequences reads the weights once instead
// of eight times. The unit is the token, as in llama.cpp's `llama_batch`:
//
//     BatchItem(slot, token, position, wantsLogits)
//
//   slot         which sequence's KV cache this token belongs to (`0..<slotCount`)
//   position     where it goes in that sequence; per slot the positions of one batch are consecutive and start at the slot's length
//   wantsLogits  whether the caller will sample from this token's output. Every decode token does; of a prompt chunk, only the
//                last token does, so the output head (the biggest matrix of a small model) is run for those rows alone
//
// Two kinds of batch fall out of one definition. A *decode batch* has one token per sequence. A *prefill chunk* has several
// consecutive positions of one sequence; each token attends to the earlier tokens of its own chunk because every key and value of
// the batch is written to the cache before attention reads it, and each token sees only `position + 1` of them. A scheduler mixes
// both in one batch (continuous batching).
//
// The contract that makes batching testable: **a sequence's logits do not depend on what else is in the batch.** The Metal backend
// keeps every reduction in the order of its single-token kernel, so the logits of an item equal, bit for bit, what the single-token
// step gives for the same sequence; the CPU backend is that single-token step, run per slot.

import Foundation

public struct BatchItem: Equatable, Sendable {
    public var slot: Int
    public var token: Int
    public var position: Int
    public var wantsLogits: Bool

    public init(slot: Int, token: Int, position: Int, wantsLogits: Bool = true) {
        self.slot = slot
        self.token = token
        self.position = position
        self.wantsLogits = wantsLogits
    }
}

public enum BatchError: Error, Equatable, CustomStringConvertible {
    case emptyBatch
    case tooManyItems(count: Int, maximum: Int)
    case slotOutOfRange(slot: Int, slotCount: Int)
    /// Within a batch the tokens of one slot must continue the slot's cache: `expected` is the next free position of that slot,
    /// counting the earlier items of the same batch.
    case positionNotSequential(slot: Int, expected: Int, got: Int)
    case capacityExceeded(slot: Int, position: Int, capacity: Int)

    public var description: String {
        switch self {
        case .emptyBatch:
            return "a batch needs at least one token"
        case .tooManyItems(let count, let maximum):
            return "the batch has \(count) tokens, but the backend runs at most \(maximum) at a time"
        case .slotOutOfRange(let slot, let count):
            return "slot \(slot) is outside the backend's \(count) slots"
        case .positionNotSequential(let slot, let expected, let got):
            return "slot \(slot) holds positions up to \(expected), so its next token goes to position \(expected), not \(got)"
        case .capacityExceeded(let slot, let position, let capacity):
            return "position \(position) of slot \(slot) does not fit: a slot holds \(capacity) positions"
        }
    }
}

public protocol BatchDecoderBackend: AnyObject {
    /// How many logits a row of `stepBatch`'s result has.
    var vocabularySize: Int { get }
    /// How many independent sequences the backend can hold at once.
    var slotCount: Int { get }
    /// How many positions one slot can hold.
    var capacity: Int { get }
    /// The most tokens one `stepBatch` call accepts.
    var maxBatchSize: Int { get }
    /// The KV cache's size and shape, for the start-up report.
    var kvLayout: KVLayout { get }

    /// How many positions `slot` holds now.
    func cachedLength(slot: Int) throws -> Int
    /// Forgets every position of `slot` from `length` on; the other slots are not touched.
    func truncateCache(slot: Int, to length: Int) throws
    /// Runs the whole batch in one forward pass and appends every token's key and value to its slot. Returns the logits of the items
    /// that asked for them, in item order (so the result has `items.filter(\.wantsLogits).count` rows). A batch that is refused, or
    /// that fails, leaves every slot as it was.
    func stepBatch(_ items: [BatchItem]) throws -> [[Float]]
}

enum BatchValidation {
    /// Checks a batch against the state of the backend, before anything runs. `lengths` are the slots' current lengths.
    static func check(
        _ items: [BatchItem], lengths: [Int], capacity: Int, vocabularySize: Int, maxBatchSize: Int
    ) throws {
        guard !items.isEmpty else { throw BatchError.emptyBatch }
        guard items.count <= maxBatchSize else { throw BatchError.tooManyItems(count: items.count, maximum: maxBatchSize) }
        var next = lengths
        for item in items {
            guard (0..<vocabularySize).contains(item.token) else {
                throw ModelError.invalidToken(item.token, vocabularySize: vocabularySize)
            }
            guard (0..<lengths.count).contains(item.slot) else {
                throw BatchError.slotOutOfRange(slot: item.slot, slotCount: lengths.count)
            }
            guard item.position == next[item.slot] else {
                throw BatchError.positionNotSequential(slot: item.slot, expected: next[item.slot], got: item.position)
            }
            guard item.position < capacity else {
                throw BatchError.capacityExceeded(slot: item.slot, position: item.position, capacity: capacity)
            }
            next[item.slot] += 1
        }
    }
}
