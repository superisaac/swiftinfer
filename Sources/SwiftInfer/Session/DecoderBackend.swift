// DecoderBackend: what a generation session needs from a model, whatever computes it.
//
// Course: P040 (the decode step), P039 (prefill is the same step run over the prompt). Plan sections 6.2 and 7.5.
//
// The CPU reference model (M4) and the Metal model (M5) both conform, so the session, the sampler and the CLI are written once
// and the two backends can be compared on identical inputs. The contract is small on purpose:
//
//   step(token, position)  Runs one token through all layers. Appends that token's keys and values to the cache for every
//                          layer, then returns the logits for the next token, one per vocabulary entry. `position` must be
//                          the next free cache position: positions are sequential (P022).
//   truncateCache(to:)     Forgets every cached position from `length` on: prefix reuse and rollback (M6).
//
// Prefill has no method of its own. Plan decision D6: the prompt is run through `step` one token at a time, which fills the
// cache as a side effect, and only the logits of the last prompt token are used.

public protocol DecoderBackend {
    /// How many logits `step` returns.
    var vocabularySize: Int { get }
    /// How many positions the cache can hold.
    var capacity: Int { get }
    /// How many positions are cached now.
    var cachedLength: Int { get }

    mutating func step(token: Int, position: Int) throws -> [Float]
    mutating func truncateCache(to length: Int) throws
}
