// CPUBatchModel: the oracle of batching (M13; plan 7.12; course P045).
//
// A batch is only a way of asking for several independent single-token steps at once, so the reference for a batch is the list of
// those steps: one `CPUModel` per slot, each with its own KV cache, and every token of the batch run through its slot's model in
// order. There is no batched arithmetic here to get wrong, which is the point: the Metal model's batch kernels are compared with
// this (and, bit for bit, with Metal's own single-token step), so "the batch kernels agree with the oracle" has one meaning.
//
// What it does add is the part a scheduler relies on:
//   - the whole batch is checked before any token runs, so a refused batch has no effect;
//   - a batch that fails half way (a non-finite value in a layer, say) is rolled back in every slot it touched;
//   - a token that nobody samples from does not pay for the output head (`wantsLogits`).

import Foundation

public final class CPUBatchModel: BatchDecoderBackend {
    public let weights: ModelWeights
    public let slotCount: Int
    public let maxBatchSize: Int
    public let kvLayout: KVLayout
    private var models: [CPUModel]

    /// `--trace-moe`: called with each layer's routing decision of each token, whatever its slot.
    public var onMoE: ((MoERoute) -> Void)? {
        didSet { for index in models.indices { models[index].onMoE = onMoE } }
    }

    /// - Parameters:
    ///   - capacity: positions one slot reserves.
    ///   - slots: how many sequences the model holds at once.
    ///   - maxBatchSize: the most tokens one `stepBatch` call takes. The CPU has no real limit; the scheduler's budget is what bounds it.
    public init(
        weights: ModelWeights, capacity: Int, slots: Int, maxBatchSize: Int = 64, layoutStyle: KVLayoutStyle = .headMajor
    ) throws {
        let config = weights.config
        // The reported layout is the whole cache; each slot's own model holds a one-slot layout of the same shape, and the sum of the
        // allocations is exactly this budget.
        kvLayout = try KVLayout(
            layerCount: config.blockCount, headCount: config.headCountKV, headDimension: config.headDimension,
            capacity: capacity, slotCount: slots, style: layoutStyle)
        guard maxBatchSize >= 1 else { throw BatchError.tooManyItems(count: 1, maximum: maxBatchSize) }
        self.weights = weights
        self.slotCount = slots
        self.maxBatchSize = maxBatchSize
        models = try (0..<slots).map { _ in try CPUModel(weights: weights, capacity: capacity, layoutStyle: layoutStyle) }
    }

    public var vocabularySize: Int { weights.vocabularySize }
    public var capacity: Int { kvLayout.capacity }

    public func cachedLength(slot: Int) throws -> Int {
        try checkSlot(slot)
        return models[slot].cachedLength
    }

    public func truncateCache(slot: Int, to length: Int) throws {
        try checkSlot(slot)
        try models[slot].truncateCache(to: length)
    }

    public func stepBatch(_ items: [BatchItem]) throws -> [[Float]] {
        try BatchValidation.check(
            items, lengths: models.map(\.cachedLength), capacity: capacity, vocabularySize: vocabularySize, maxBatchSize: maxBatchSize)
        var startLengths: [Int: Int] = [:]
        var rows: [[Float]] = []
        do {
            for item in items {
                if startLengths[item.slot] == nil { startLengths[item.slot] = models[item.slot].cachedLength }
                let logits = try models[item.slot].step(token: item.token, position: item.position, computeLogits: item.wantsLogits)
                if item.wantsLogits { rows.append(logits) }
            }
        } catch {
            // A step that fails leaves its own slot as it was (CPUModel's rule); the slots that finished their tokens earlier in the
            // batch are cut back too, so that the batch as a whole leaves no trace.
            for (slot, length) in startLengths { try? models[slot].truncateCache(to: length) }
            throw error
        }
        return rows
    }

    private func checkSlot(_ slot: Int) throws {
        guard (0..<slotCount).contains(slot) else { throw KVCacheError.slotOutOfRange(slot, slotCount: slotCount) }
    }
}
