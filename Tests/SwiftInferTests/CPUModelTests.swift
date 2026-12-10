// M4 tests, part 7: the CPU model against an independent reference (verification layers 5 and 6, plan section 8).
//
// The reference (Support/TinyModel.swift) runs the whole sequence at once in Double, with a causal mask and no cache, and writes
// RoPE as one formula per feature. The model under test runs one token at a time through a KV cache, in Float32 with Double sums.
// They share no code, and they must agree on the logits of every position within 1e-4: the exit criterion "cached logits equal
// full-recompute logits". Each convention of the plan that a kernel implements is exercised by a model that depends on it, and
// the sensitivity tests show that the comparison would notice if the reference were run with the wrong convention.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · CPU model against the full-sequence reference")
struct CPUModelTests {
    /// Ten tokens of a vocabulary of 40, with a repeat (22 at positions 5 and 6) so that position matters.
    static let tokens = [5, 17, 3, 39, 0, 22, 22, 8, 31, 12]

    struct Case: CustomTestStringConvertible, Sendable {
        let name: String
        let spec: TinyModelSpec
        var testDescription: String { name }
    }

    static let cases: [Case] = [
        Case(name: "F32 weights, 4 query heads on 2 KV heads (GQA), separate head", spec: TinyModelSpec()),
        Case(name: "F16 weights", spec: TinyModelSpec(matrixType: .f16)),
        Case(name: "Q8_0 weights", spec: TinyModelSpec(matrixType: .q8_0)),
        Case(name: "Q4_0 weights", spec: TinyModelSpec(matrixType: .q4_0)),
        Case(name: "plain multi-head attention: 4 KV heads", spec: TinyModelSpec(kvHeads: 4)),
        Case(name: "multi-query attention: 1 KV head", spec: TinyModelSpec(kvHeads: 1)),
        Case(name: "C9 · tied head", spec: TinyModelSpec(tiedHead: true)),
        Case(name: "C9 · tied head with Q8_0 weights", spec: TinyModelSpec(matrixType: .q8_0, tiedHead: true)),
        Case(name: "partial rotary: 4 of 8 features rotate", spec: TinyModelSpec(ropeDimensions: 4)),
        Case(name: "one block", spec: TinyModelSpec(blocks: 1)),
        Case(name: "three blocks", spec: TinyModelSpec(blocks: 3)),
        Case(name: "head dimension 16 from key_length: q and the output projection are not square", spec: TinyModelSpec(keyLength: 16)),
        Case(name: "C12 · a large epsilon (0.05) and a small RoPE base (100)", spec: TinyModelSpec(ropeBase: 100, epsilon: 0.05)),
        Case(name: "another seed", spec: TinyModelSpec(seed: 99)),
    ]

    /// The logits of every position, from a model that was fed one token at a time.
    static func cachedLogits(_ model: TinyModel, tokens: [Int], capacity: Int? = nil) throws -> [[Float]] {
        var cpu = try CPUModel(weights: try model.weights(), capacity: capacity ?? tokens.count)
        return try tokens.enumerated().map { try cpu.step(token: $1, position: $0) }
    }

    /// The largest absolute difference between two sets of logits, over every position and every token.
    static func worstDifference(_ actual: [[Float]], _ expected: [[Double]]) -> Double {
        zip(actual, expected).map { zip($0, $1).map { abs(Double($0) - $1) }.max() ?? 0 }.max() ?? 0
    }

    // MARK: Cached against recomputed

    @Test("cached logits equal the logits of a full-sequence recompute within 1e-4, at every position",
          arguments: CPUModelTests.cases)
    func cachedEqualsRecompute(_ item: Case) throws {
        let model = TinyModel(item.spec)
        let expected = model.reference.logits(tokens: Self.tokens)
        let actual = try Self.cachedLogits(model, tokens: Self.tokens)
        #expect(actual.count == Self.tokens.count && actual.allSatisfy { $0.count == item.spec.vocabulary })
        #expect(actual.allSatisfy { $0.allSatisfy(\.isFinite) })
        for position in Self.tokens.indices {
            let worst = Self.worstDifference([actual[position]], [expected[position]])
            #expect(worst < 1e-4, "position \(position): the largest difference is \(worst)")
        }
    }

    @Test("the reference is a real oracle: the logits are not flat, and they differ between positions and between models")
    func referenceIsInformative() {
        let logits = TinyModel(TinyModelSpec()).reference.logits(tokens: Self.tokens)
        let spread = (logits.last ?? []).max()! - (logits.last ?? []).min()!
        #expect(spread > 3, "the logits of the last position span only \(spread)")
        #expect(logits[5] != logits[6], "the same token at two positions must give two different results")
        #expect(logits.last != TinyModel(TinyModelSpec(seed: 2)).reference.logits(tokens: Self.tokens).last)
    }

    @Test("the comparison has teeth: a reference with the wrong RoPE pairing, epsilon or base disagrees by far more than 1e-4")
    func sensitivity() throws {
        let model = TinyModel(TinyModelSpec(ropeBase: 100, epsilon: 0.05))
        let actual = try Self.cachedLogits(model, tokens: Self.tokens)
        func gap(_ change: (inout ReferenceTransformer) -> Void) -> Double {
            var reference = model.reference
            change(&reference)
            return Self.worstDifference(actual, reference.logits(tokens: Self.tokens))
        }
        #expect(gap { _ in } < 1e-4, "the unchanged reference agrees")
        #expect(gap { $0.pairing = .halves } > 1e-2, "C6: halves instead of adjacent pairs")
        #expect(gap { $0.epsilon = 1e-5 } > 1e-3, "C12: the epsilon does not matter")
        #expect(gap { $0.ropeBase = 10_000 } > 1e-3, "the RoPE base does not matter")
        #expect(gap { $0.rotatedFeatures = 4 } > 1e-3, "the number of rotated features does not matter")
    }

    @Test("partial rotary matters: rotating 4 of 8 features differs from rotating all 8 in the model, and the reference follows")
    func partialRotaryMatters() throws {
        let full = try Self.cachedLogits(TinyModel(TinyModelSpec()), tokens: Self.tokens)
        let partial = try Self.cachedLogits(TinyModel(TinyModelSpec(ropeDimensions: 4)), tokens: Self.tokens)
        // Same weights (same seed), different rotation: the logits must differ after the first position.
        #expect(zip(full.last ?? [], partial.last ?? []).contains { abs($0 - $1) > 1e-3 })
    }

    @Test("the capacity of the cache does not change the logits: positions beyond the current one are never read")
    func capacityIsInvisible() throws {
        let model = TinyModel(TinyModelSpec())
        let tight = try Self.cachedLogits(model, tokens: Self.tokens, capacity: Self.tokens.count)
        let roomy = try Self.cachedLogits(model, tokens: Self.tokens, capacity: 64)
        #expect(tight == roomy, "bit for bit: only the strides of the layout differ")
    }

    @Test("C9 · a tied head gives the same logits as a separate head that is a copy of the embedding, bit for bit")
    func tiedEqualsCopy() throws {
        let tiedModel = TinyModel(TinyModelSpec(matrixType: .q8_0, tiedHead: true, seed: 5))
        let copiedFile = try tiedModel.file { builder in
            let embedding = builder.tensors.first { $0.name == "token_embd.weight" }!
            var head = TensorSpec("output.weight", dims: embedding.dims, typeID: embedding.typeID)
            head.data = embedding.data
            builder.tensors.append(head)
        }
        let copied = try ModelWeights(file: copiedFile)
        #expect(!copied.outputIsTied, "the copy is a separate tensor")
        var separate = try CPUModel(weights: copied, capacity: Self.tokens.count)
        var tied = try CPUModel(weights: try tiedModel.weights(), capacity: Self.tokens.count)
        for (position, token) in Self.tokens.enumerated() {
            #expect(try tied.step(token: token, position: position) == separate.step(token: token, position: position), "position \(position)")
        }
    }

    // MARK: The cache in use

    @Test("rolling back and stepping again reproduces the same logits, bit for bit, and a different token gives different ones")
    func rollback() throws {
        let model = TinyModel(TinyModelSpec())
        var cpu = try CPUModel(weights: try model.weights(), capacity: 16)
        let first = try Self.tokens.enumerated().map { try cpu.step(token: $1, position: $0) }
        #expect(cpu.cachedLength == 10)

        try cpu.truncateCache(to: 4)
        #expect(cpu.cachedLength == 4)
        // A different token at position 4 leaves stale values in later slots, which must never be read.
        let other = try cpu.step(token: 9, position: 4)
        #expect(other != first[4])
        try cpu.truncateCache(to: 4)
        let again = try Self.tokens.enumerated().dropFirst(4).map { try cpu.step(token: $1, position: $0) }
        #expect(again == Array(first.dropFirst(4)), "the original continuation, after a detour that wrote over the same slots")

        try cpu.truncateCache(to: 0)
        let whole = try Self.tokens.enumerated().map { try cpu.step(token: $1, position: $0) }
        #expect(whole == first, "from an empty cache again")
    }

    @Test("a position that is not the next one is refused, with the cache unchanged, and the model carries on")
    func positionErrors() throws {
        var cpu = try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 8)
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 0, got: 1)) { try cpu.step(token: 1, position: 1) }
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 0, got: -1)) { try cpu.step(token: 1, position: -1) }
        #expect(cpu.cachedLength == 0)
        _ = try cpu.step(token: 1, position: 0)
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 1, got: 0)) { try cpu.step(token: 2, position: 0) }
        #expect(throws: KVCacheError.positionNotSequential(layer: 0, expected: 1, got: 2)) { try cpu.step(token: 2, position: 2) }
        #expect(cpu.cachedLength == 1)

        // After all those refusals the model gives what a model that never saw them gives.
        var fresh = try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 8)
        _ = try fresh.step(token: 1, position: 0)
        #expect(try cpu.step(token: 2, position: 1) == fresh.step(token: 2, position: 1))
    }

    @Test("a token outside the vocabulary is refused with the cache unchanged")
    func tokenErrors() throws {
        var cpu = try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 4)
        for bad in [-1, 40, 1_000_000, Int.max, Int.min] {
            #expect(throws: ModelError.invalidToken(bad, vocabularySize: 40)) { try cpu.step(token: bad, position: 0) }
        }
        #expect(cpu.cachedLength == 0)
        #expect(try cpu.step(token: 39, position: 0).count == 40, "the last valid token works")
    }

    @Test("when the cache is full, the next step is refused and nothing is written; rolling back makes room")
    func capacity() throws {
        var cpu = try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 3)
        #expect(cpu.capacity == 3 && cpu.vocabularySize == 40)
        for position in 0..<3 { _ = try cpu.step(token: position, position: position) }
        #expect(throws: KVCacheError.capacityExceeded(position: 3, capacity: 3)) { try cpu.step(token: 3, position: 3) }
        #expect(cpu.cachedLength == 3)
        try cpu.truncateCache(to: 2)
        #expect(try cpu.step(token: 4, position: 2).count == 40)
    }

    @Test("the cache is allocated once, at the size the layout derives: 2 · layers · capacity · KV heads · head dimension · 4 bytes")
    func allocation() throws {
        let cpu = try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 10)
        #expect(cpu.cache.allocatedBytes == 2 * 2 * 10 * 2 * 8 * 4)                  // L = 2, T = 10, Hkv = 2, dh = 8
        #expect(cpu.cache.allocatedBytes == cpu.cache.layout.budgetBytes)
        #expect(throws: KVCacheError.self) { try CPUModel(weights: try TinyModel(TinyModelSpec()).weights(), capacity: 0) }
    }

    @Test("a step leaves every layer with the same number of positions")
    func layersStayInStep() throws {
        var cpu = try CPUModel(weights: try TinyModel(TinyModelSpec(blocks: 3)).weights(), capacity: 8)
        for position in 0..<5 {
            _ = try cpu.step(token: position, position: position)
            #expect(cpu.cache.counts == [position + 1, position + 1, position + 1])
        }
    }

    /// Where a deliberately broken model stops. Each fault is a matrix with 64 columns (the feed-forward width) where 32 (the
    /// embedding width) are fed in, so the matrix product refuses it.
    enum Fault: CaseIterable, CustomTestStringConvertible, Sendable {
        case keyOfLayer1, valueOfLayer2, head

        var testDescription: String {
            switch self {
            case .keyOfLayer1: "layer 1's key matrix is too wide: the step stops after layer 0 has stored its position, layer 1 not yet"
            case .valueOfLayer2: "layer 2's value matrix is too wide: the step stops after layers 0 and 1 have stored theirs"
            case .head: "the output head is too wide: the step stops after every layer has stored its position"
            }
        }
    }

    @Test("a step that fails half way leaves no trace: wherever it stops, every layer is back at the length the step started with",
          arguments: CPUModelTests.Fault.allCases)
    func failedStepLeavesNoTrace(_ fault: Fault) throws {
        // A file that passes the checks of `ModelWeights` cannot make a step fail, so the broken model is assembled from the parts
        // of a valid one (the internal initializer exists for this).
        let good = try TinyModel(TinyModelSpec(blocks: 3)).weights()
        let baseDense = good.layers[0].dense!
        let tooWide = baseDense.down                                         // [feedForward, embedding]: 64 columns
        func layer(_ base: LayerWeights, key: TensorInfo? = nil, value: TensorInfo? = nil) -> LayerWeights {
            LayerWeights(
                attentionNorm: base.attentionNorm, query: base.query, key: key ?? base.key, value: value ?? base.value,
                output: base.output, feedForwardNorm: base.feedForwardNorm, feedForward: base.feedForward)
        }
        var layers = good.layers
        var head = good.outputProjection
        switch fault {
        case .keyOfLayer1: layers[1] = layer(layers[1], key: tooWide)
        case .valueOfLayer2: layers[2] = layer(layers[2], value: tooWide)
        case .head: head = tooWide
        }
        let broken = ModelWeights(
            file: good.file, config: good.config, tokenEmbedding: good.tokenEmbedding, outputNorm: good.outputNorm,
            outputProjection: head, layers: layers)

        // The same step on the unbroken model stores a position in every layer, so this is what a failure has to take back.
        var healthy = try CPUModel(weights: good, capacity: 8)
        _ = try healthy.step(token: 3, position: 0)
        #expect(healthy.cache.counts == [1, 1, 1])

        var cpu = try CPUModel(weights: broken, capacity: 8)
        #expect(throws: FormatError.lengthMismatch(what: "the vector", expected: 64, actual: 32)) {
            try cpu.step(token: 3, position: 0)
        }
        #expect(cpu.cache.counts == [0, 0, 0], "the layers that had run are cut back, so they agree again")
        #expect(cpu.cachedLength == 0)
    }

    @Test("what the cache holds (P022): layer 0's key after RoPE at its own position, and its value unrotated, head by head")
    func cacheContents() throws {
        // The logits cannot show an error in the positions the model gives to RoPE: attention scores depend only on the distance
        // between two positions, so rotating every query and key one position too far leaves every logit as it was (a planted bug
        // that did exactly that passed every logit test). The cache shows it. For layer 0 the expected key and value follow from
        // the embedding alone, with kernels that have tests of their own, so this checks the wiring: which position, which norm,
        // which projection, and which slot of the cache.
        for spec in [TinyModelSpec(), TinyModelSpec(ropeDimensions: 4), TinyModelSpec(kvHeads: 1), TinyModelSpec(keyLength: 16)] {
            let weights = try TinyModel(spec).weights()
            let config = weights.config
            var cpu = try CPUModel(weights: weights, capacity: Self.tokens.count)
            for (position, token) in Self.tokens.enumerated() { _ = try cpu.step(token: token, position: position) }

            let block = weights.layers[0]
            let size = config.headDimension
            for (position, token) in Self.tokens.enumerated() {
                let embedding = try weights.file.dequantizeRow(token, of: weights.tokenEmbedding)
                let normed = cpuRMSNorm(embedding, weight: block.attentionNorm, epsilon: config.rmsEpsilon)
                var key = try cpuGEMV(block.key, in: weights.file, x: normed)
                let value = try cpuGEMV(block.value, in: weights.file, x: normed)
                let angles = RopeAngles(position: position, rotatedFeatures: config.ropeDimensionCount, base: config.ropeFrequencyBase)
                cpuRope(&key, angles: angles, headCount: config.headCountKV, headDimension: size, style: config.spec.ropeStyle)
                for head in 0..<config.headCountKV {
                    let start = cpu.cache.layout.offset(layer: 0, head: head, position: position)
                    #expect(Array(cpu.cache.keys[start ..< start + size]) == Array(key[head * size ..< (head + 1) * size]),
                            "key at position \(position), KV head \(head), \(spec.keyLength.map { "key_length \($0)" } ?? "default head size")")
                    #expect(Array(cpu.cache.values[start ..< start + size]) == Array(value[head * size ..< (head + 1) * size]),
                            "value at position \(position), KV head \(head)")
                }
            }
            // Position 0 is the one place where the rotation is the identity, so the first key is the plain projection. This
            // part does not use the library's RoPE at all.
            let firstEmbedding = try weights.file.dequantizeRow(Self.tokens[0], of: weights.tokenEmbedding)
            let firstNormed = cpuRMSNorm(firstEmbedding, weight: block.attentionNorm, epsilon: config.rmsEpsilon)
            let plainKey = try cpuGEMV(block.key, in: weights.file, x: firstNormed)
            for head in 0..<config.headCountKV {
                let start = cpu.cache.layout.offset(layer: 0, head: head, position: 0)
                #expect(Array(cpu.cache.keys[start ..< start + size]) == Array(plainKey[head * size ..< (head + 1) * size]),
                        "the key at position 0 is not rotated (KV head \(head))")
            }
        }
    }

    @Test("causality: the logits at a position depend on the tokens up to it and on nothing after it")
    func causality() throws {
        let model = TinyModel(TinyModelSpec())
        let whole = try Self.cachedLogits(model, tokens: Self.tokens)
        let prefix = try Self.cachedLogits(model, tokens: Array(Self.tokens.prefix(6)))
        #expect(Array(whole.prefix(6)) == prefix)
        var changed = Self.tokens
        changed[7] = (changed[7] + 1) % 40
        let altered = try Self.cachedLogits(model, tokens: changed)
        #expect(Array(altered.prefix(7)) == Array(whole.prefix(7)), "a change at position 7 cannot reach positions 0 to 6")
        #expect(altered[7] != whole[7])
    }
}
