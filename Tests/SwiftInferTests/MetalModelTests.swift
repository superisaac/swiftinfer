// M5 tests, part 4: the Metal model against the CPU model (verification layers 5 and 6; plan 7.8, decisions D4 and D6; course P040 to P042).
//
// The CPU model is the oracle (M4 showed that it agrees with an independent Double transformer to 1.6e-6 on tiny models). Here the
// same weights go through the Metal model, and every named intermediate of every position is compared in order, so a disagreement
// names the first kernel that is wrong. The tiny models of M4 give the coverage of conventions (GQA, MQA, tied head, partial
// rotary, a head dimension that is not the embedding divided by the heads, an odd epsilon and base) and SmolLM2 gives the depth.
//
// What else is pinned here, because the plan promises it: one command buffer per token (D4, confirmed by a counter), capture mode
// changes nothing it observes, rollback is exact, a refused step leaves no trace, and a weight format with no kernel is refused by
// name when the model is built, not when the first token meets it.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M5 · The Metal model against the CPU model")
struct MetalModelTests {
    /// Ten tokens of a vocabulary of 40, with a repeat so that position matters.
    static let tokens = CPUModelTests.tokens

    /// The tiny models of M4 that the GPU can run. Q4_0 has no kernel before M9; `unsupportedFormats` shows that it is refused.
    static let cases = CPUModelTests.cases.filter { $0.spec.matrixType != .q4_0 }

    /// Tiny MoE models for M8: 2 to 4 experts, top-1 to top-3, GQA and MHA, F32 and Q8_0 weights.
    static let moeCases = [
        TinyModelSpec(blocks: 1, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 266, seed: 31, includeToyTokenizer: true,
                      experts: 2, expertsUsed: 1, expertFeedForward: 12),
        TinyModelSpec(blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 266, seed: 32, includeToyTokenizer: true,
                      experts: 3, expertsUsed: 2, expertFeedForward: 12),
        TinyModelSpec(blocks: 2, embedding: 32, heads: 4, kvHeads: 4, feedForward: 32, vocabulary: 266,
                      matrixType: .q8_0, seed: 33, includeToyTokenizer: true, experts: 4, expertsUsed: 3, expertFeedForward: 32),
    ]

    /// Kernels dispatched by one decode step: the embedding, 16 per block, the final norm and the output matrix.
    static func dispatches(blocks: Int) -> Int { 1 + 16 * blocks + 2 }

    // MARK: Against the CPU model

    @Test("every named intermediate of every position equals the CPU model's within the calibrated tolerance, and nothing is skipped",
          arguments: MetalModelTests.cases)
    func capturesMatch(_ item: CPUModelTests.Case) throws {
        let weights = try TinyModel(item.spec).weights()
        let report = try compareMetalWithCPU(weights: weights, tokens: Self.tokens)
        #expect(report.isWithinTolerance, "\(report.summary)")
        let perStep = CaptureName.sequence(layerCount: item.spec.blocks).count
        #expect(report.positions.count == Self.tokens.count && report.captureCount == Self.tokens.count * perStep)
        for position in report.positions {
            #expect(position.differences.map(\.name) == CaptureName.sequence(layerCount: item.spec.blocks))
        }
        // The tolerance is not what lets these pass: the closest capture of any of the 13 models uses under 1% of its allowance
        // (measured on 2026-12-10: between 0.004 and 0.009, absolute errors of 1e-6 to 3e-6), and the bound here is five times that.
        let worst = try #require(report.worst)
        #expect(worst.difference.worstRatio < 0.05, "the closest is \(worst.difference.name) at \(worst.difference.worstRatio) of its allowance")
    }

    @Test("the logits of every position agree with the CPU model's, have the same top token, and agree with the Double reference within 1e-4",
          arguments: MetalModelTests.cases)
    func logitsMatch(_ item: CPUModelTests.Case) throws {
        let tiny = TinyModel(item.spec)
        let weights = try tiny.weights()
        var cpu = try CPUModel(weights: weights, capacity: Self.tokens.count)
        let gpu = try MetalModel(weights: weights, capacity: Self.tokens.count)
        let reference = tiny.reference.logits(tokens: Self.tokens)
        for (position, token) in Self.tokens.enumerated() {
            let expected = try cpu.step(token: token, position: position)
            let actual = try gpu.step(token: token, position: position)
            #expect(actual.count == item.spec.vocabulary && actual.allSatisfy { $0.isFinite })
            #expect(argmax(actual) == argmax(expected), "position \(position)")
            #expect(actual.maxDifference(from: expected) < 1e-4, "position \(position): \(actual.maxDifference(from: expected))")
            let worst = CPUModelTests.worstDifference([actual], [reference[position]])
            #expect(worst < 1e-4, "position \(position): the Double reference differs by \(worst)")
        }
        #expect(gpu.cachedLength == Self.tokens.count)
    }

    @Test("the greedy tokens of a longer run equal the CPU model's, step by step, on several seeds", arguments: [1, 2, 3, 4, 5, 6])
    func greedyEqualsCPU(seed: UInt64) throws {
        let weights = try TinyModel(TinyModelSpec(vocabulary: 64, seed: seed)).weights()
        let steps = 40
        var cpu = try CPUModel(weights: weights, capacity: steps)
        let gpu = try MetalModel(weights: weights, capacity: steps)
        var cpuToken = 7, gpuToken = 7
        for position in 0..<steps {
            let expected = try cpu.step(token: cpuToken, position: position)
            let actual = try gpu.step(token: gpuToken, position: position)
            cpuToken = argmax(expected)
            gpuToken = argmax(actual)
            #expect(gpuToken == cpuToken, "seed \(seed), step \(position)")
            if gpuToken != cpuToken { return }
        }
    }

    // MARK: Capture mode and the command-buffer counter

    @Test("capture mode changes nothing: the logits are the same bits with and without a capture closure, and a run is repeatable",
          arguments: Array(MetalModelTests.cases.prefix(4)))
    func captureModeIsInvisible(_ item: CPUModelTests.Case) throws {
        let weights = try TinyModel(item.spec).weights()
        let plain = try MetalModel(weights: weights, capacity: Self.tokens.count)
        let observed = try MetalModel(weights: weights, capacity: Self.tokens.count)
        let again = try MetalModel(weights: weights, capacity: Self.tokens.count)
        for (position, token) in Self.tokens.enumerated() {
            let log = CaptureLog()
            let withCapture = try observed.step(token: token, position: position, capture: log.record)
            let without = try plain.step(token: token, position: position)
            #expect(withCapture == without, "position \(position)")
            #expect(try again.step(token: token, position: position) == without, "position \(position): a repeated run differs")
            #expect(log.captures.last?.name == CaptureName.logits && log.captures.last?.values == without,
                    "result_output is the logits the step returns")
        }
    }

    @Test("D4 · one command buffer per token: building a model commits none, a step commits one, a refused step commits none")
    func oneCommandBufferPerToken() throws {
        let weights = try TinyModel(TinyModelSpec(blocks: 3)).weights()
        let context = try MetalContext()
        let model = try MetalModel(weights: weights, capacity: 8, context: context)
        #expect(context.commandBuffersCommitted == 0, "building a model runs no GPU work")
        #expect(model.lastDispatchCount == 0 && model.lastStepTiming == nil)
        for position in 0..<5 {
            _ = try model.step(token: position, position: position)
            #expect(context.commandBuffersCommitted == position + 1, "after step \(position)")
            #expect(model.lastDispatchCount == Self.dispatches(blocks: 3), "the count does not grow with the context")
        }
        _ = try? model.step(token: 999, position: 5)
        _ = try? model.step(token: 1, position: 9)
        #expect(context.commandBuffersCommitted == 5, "a refused step does no GPU work")
        let timing = try #require(model.lastStepTiming)
        #expect(timing.gpuSeconds > 0 && timing.encodeSeconds >= 0 && timing.waitSeconds >= timing.gpuSeconds * 0.5)
    }

    @Test("capture mode commits one command buffer per capture, plus the last one: the slow path that the counter tells from the fast one",
          arguments: [1, 2, 3])
    func captureModeCommitsPerCapture(blocks: Int) throws {
        let weights = try TinyModel(TinyModelSpec(blocks: blocks)).weights()
        let context = try MetalContext()
        let model = try MetalModel(weights: weights, capacity: 4, context: context)
        let log = CaptureLog()
        _ = try model.step(token: 3, position: 0, capture: log.record)
        #expect(log.captures.count == 3 + 9 * blocks)
        #expect(context.commandBuffersCommitted == log.captures.count + 1)
        #expect(model.lastDispatchCount == Self.dispatches(blocks: blocks), "the same kernels run in capture mode")
        _ = try model.step(token: 4, position: 1)
        #expect(context.commandBuffersCommitted == log.captures.count + 2, "a plain step after a captured one is one command buffer again")
    }

    @Test("the dispatch count of a step is the same for every position and every format, and counts exactly what the encoder was asked for",
          arguments: [GGMLType.f32, .f16, .q8_0])
    func dispatchCounts(type: GGMLType) throws {
        for blocks in [1, 2, 4] {
            let weights = try TinyModel(TinyModelSpec(blocks: blocks, matrixType: type)).weights()
            let model = try MetalModel(weights: weights, capacity: 6)
            for position in [0, 1, 5] {
                if position > 1 { try model.truncateCache(to: 0); for p in 0..<position { _ = try model.step(token: 1, position: p) } }
                _ = try model.step(token: 2, position: model.cachedLength)
                #expect(model.lastDispatchCount == Self.dispatches(blocks: blocks), "\(type.name), \(blocks) blocks, position \(position)")
            }
        }
    }

    // MARK: The cache

    @Test("rolling back and running on gives exactly the logits of a model that never went further: the stale entries are unreachable")
    func rollback() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()
        let model = try MetalModel(weights: weights, capacity: 12)
        let first = [5, 17, 3, 39, 0, 22]
        for (position, token) in first.enumerated() { _ = try model.step(token: token, position: position) }
        try model.truncateCache(to: 3)
        #expect(model.cachedLength == 3)

        let second = [8, 31, 12, 7]
        var resumed: [[Float]] = []
        for (offset, token) in second.enumerated() { resumed.append(try model.step(token: token, position: 3 + offset)) }

        let fresh = try MetalModel(weights: weights, capacity: 12)
        var expected: [[Float]] = []
        for (position, token) in (first.prefix(3) + second).enumerated() {
            let logits = try fresh.step(token: token, position: position)
            if position >= 3 { expected.append(logits) }
        }
        #expect(resumed == expected, "bit for bit")

        // And to nothing at all: the model starts over.
        try model.truncateCache(to: 0)
        let restarted = try model.step(token: first[0], position: 0)
        let initial = try MetalModel(weights: weights, capacity: 12)
        #expect(restarted == (try initial.step(token: first[0], position: 0)))
    }

    @Test("M6 · prefix reuse on the GPU: a warm prefill truncates the cache to the common prefix and gives a cold run's logits bit for bit")
    func warmPrefillMatchesCold() throws {
        let model = TinyModel(TinyModelSpec(vocabulary: 266, seed: 7, includeToyTokenizer: true))
        let file = try model.file()
        var session = try GenerationSession(
            backend: try MetalModel(weights: try ModelWeights(file: file), capacity: 16), tokenizer: try Tokenizer(file: file))
        let tokens = [72, 105, 33, 65, 66]
        let cold = try session.prefill(tokens)
        let warm = try session.prefill(tokens)
        #expect(warm.reused == tokens.count - 1)
        #expect(warm.logits == cold.logits)
        #expect(session.backend.cachedLength == tokens.count)
    }

    @Test("M8 · a tiny olmoe: every named capture equals the CPU model's, the top-k ids exactly and the weights within 1e-5",
          arguments: MetalModelTests.moeCases)
    func moeCapturesMatch(_ spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        var cpu = try CPUModel(weights: weights, capacity: Self.tokens.count)
        let gpu = try MetalModel(weights: weights, capacity: Self.tokens.count)
        for (position, token) in Self.tokens.enumerated() {
            let expected = CaptureLog()
            let actual = CaptureLog()
            _ = try cpu.step(token: token, position: position, capture: expected.record)
            _ = try gpu.step(token: token, position: position, capture: actual.record)
            #expect(actual.captures.map(\.name) == CaptureName.sequence(layerCount: spec.blocks, mixtureOfExperts: true))
            let report = try compareCaptures(reference: expected.captures, candidate: actual.captures,
                                             tolerance: modelParityTolerance)
            #expect(report.isWithinTolerance, "position \(position): \(report.summary)")
            // The plan's stricter MoE promise: ids exact, weights within 1e-5.
            let expectedByName = Dictionary(uniqueKeysWithValues: expected.captures.map { ($0.name, $0.values) })
            let actualByName = Dictionary(uniqueKeysWithValues: actual.captures.map { ($0.name, $0.values) })
            for layer in 0..<spec.blocks {
                let idsName = CaptureName.moeTopK(layer), weightsName = CaptureName.moeWeights(layer)
                #expect(actualByName[idsName] == expectedByName[idsName], "position \(position), \(idsName)")
                let weightDifference = ErrorMetrics(reference: expectedByName[weightsName] ?? [],
                                                    candidate: actualByName[weightsName] ?? []).maxAbsoluteError
                #expect(weightDifference < 1e-5, "position \(position), \(weightsName): \(weightDifference)")
            }
        }
    }

    @Test("M8 · a tiny olmoe: 32 greedy tokens from the Metal model are the CPU model's", arguments: MetalModelTests.moeCases)
    func moeGreedy(_ spec: TinyModelSpec) throws {
        let model = TinyModel(spec)
        let file = try model.file()
        let tokenizer = try Tokenizer(file: file)
        var cpu = try GenerationSession(backend: try CPUModel(weights: try ModelWeights(file: file), capacity: 64), tokenizer: tokenizer)
        var gpu = try GenerationSession(backend: try MetalModel(weights: try ModelWeights(file: file), capacity: 64), tokenizer: tokenizer)
        let prompt = [3, 7, 1]
        let expected = try cpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 32))
        let actual = try gpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 32))
        #expect(actual.tokens == expected.tokens && actual.text == expected.text)
        #expect(actual.finishReason == expected.finishReason && actual.completionTokens == expected.completionTokens)
    }

    @Test("after a run the GPU cache holds what the CPU cache holds, in the same layout, key after RoPE and value unrotated",
          arguments: [TinyModelSpec(), TinyModelSpec(kvHeads: 1), TinyModelSpec(kvHeads: 4, ropeDimensions: 4), TinyModelSpec(blocks: 3, keyLength: 16)])
    func cacheContents(spec: TinyModelSpec) throws {
        let weights = try TinyModel(spec).weights()
        var cpu = try CPUModel(weights: weights, capacity: 12)
        let gpu = try MetalModel(weights: weights, capacity: 12)
        for (position, token) in Self.tokens.enumerated() {
            _ = try cpu.step(token: token, position: position)
            _ = try gpu.step(token: token, position: position)
        }
        let layout = gpu.kvLayout
        #expect(layout == cpu.cache.layout && gpu.cache.allocatedBytes == cpu.cache.allocatedBytes)
        let keys = gpu.cache.keys.read(Float.self, count: layout.elementCount)
        let values = gpu.cache.values.read(Float.self, count: layout.elementCount)
        for layer in 0..<layout.layerCount {
            for head in 0..<layout.headCount {
                for position in 0..<Self.tokens.count {
                    let start = layout.offset(layer: layer, head: head, position: position)
                    let range = start..<(start + layout.headDimension)
                    for (name, actual, expected) in [("key", keys, cpu.cache.keys), ("value", values, cpu.cache.values)] {
                        let difference = CaptureDifference(
                            name: name, reference: Array(expected[range]), candidate: Array(actual[range]), tolerance: modelParityTolerance)
                        #expect(difference.withinTolerance && difference.largestMagnitude > 0,
                                "\(name) of layer \(layer), head \(head), position \(position): ratio \(difference.worstRatio)")
                    }
                }
            }
        }
    }

    @Test("the budget formula equals the bytes allocated for the GPU cache, exactly, and the two stores are alike")
    func budget() throws {
        let context = try MetalContext()
        for (layers, heads, dimension, capacity) in [(30, 3, 64, 256), (16, 16, 128, 64), (1, 1, 1, 1), (2, 3, 5, 7)] {
            let layout = try KVLayout(layerCount: layers, headCount: heads, headDimension: dimension, capacity: capacity)
            let cache = try MetalKVCache(layout: layout, context: context)
            #expect(layout.budgetBytes == 2 * layers * capacity * heads * dimension * 4)
            #expect(cache.allocatedBytes == layout.budgetBytes && cache.keys.length == cache.values.length)
            #expect(cache.length == 0)
            #expect(cache.keys.storageMode == .shared, "the CPU reads the cache for tests and captures")
        }
    }

    // MARK: Refusals

    /// What each of these refusals reports, as text, and the cached length after each.
    private static func refusals<Backend: DecoderBackend>(_ backend: inout Backend) throws -> [String] {
        var outcomes: [String] = []
        func attempt(_ what: String, _ body: () throws -> Void) {
            do {
                try body()
                outcomes.append("\(what): accepted")
            } catch {
                outcomes.append("\(what): \(error) [length \(backend.cachedLength)]")
            }
        }
        let size = backend.capacity
        _ = try backend.step(token: 1, position: 0)
        attempt("negative token") { _ = try backend.step(token: -1, position: 1) }
        attempt("token past the vocabulary") { _ = try backend.step(token: backend.vocabularySize, position: 1) }
        attempt("a position that skips ahead") { _ = try backend.step(token: 1, position: 3) }
        attempt("a position that repeats") { _ = try backend.step(token: 1, position: 0) }
        attempt("a negative position") { _ = try backend.step(token: 1, position: -1) }
        attempt("truncating below zero") { try backend.truncateCache(to: -1) }
        attempt("truncating past the length") { try backend.truncateCache(to: 2) }
        while backend.cachedLength < size { _ = try backend.step(token: 2, position: backend.cachedLength) }
        attempt("a step past the capacity") { _ = try backend.step(token: 1, position: size) }
        attempt("truncating a full cache past its length") { try backend.truncateCache(to: size + 1) }
        return outcomes
    }

    @Test("every refusal is the CPU model's refusal, word for word, and leaves the cache as it was")
    func refusalsMatchTheCPU() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()
        var cpu = try CPUModel(weights: weights, capacity: 4)
        var gpu = try MetalModel(weights: weights, capacity: 4)
        let expected = try Self.refusals(&cpu)
        let actual = try Self.refusals(&gpu)
        #expect(actual == expected, "\(actual)\nversus\n\(expected)")
        #expect(expected.count == 9 && expected.allSatisfy { !$0.contains("accepted") }, "\(expected)")
        #expect(gpu.cachedLength == 4 && cpu.cachedLength == 4)

        // A refusal leaves nothing behind: the next valid step gives the logits of a model that was never refused.
        let clean = try MetalModel(weights: weights, capacity: 4)
        _ = try clean.step(token: 1, position: 0)
        let probe = try MetalModel(weights: weights, capacity: 4)
        _ = try probe.step(token: 1, position: 0)
        _ = try? probe.step(token: -1, position: 1)
        _ = try? probe.step(token: 1, position: 3)
        #expect(try probe.step(token: 9, position: 1) == (try clean.step(token: 9, position: 1)))
    }

    @Test("a step that is refused for its token or position does not touch the GPU cache")
    func refusedStepLeavesTheCacheAlone() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()
        let model = try MetalModel(weights: weights, capacity: 4)
        _ = try model.step(token: 1, position: 0)
        let before = (model.cache.keys.read(Float.self, count: model.kvLayout.elementCount), model.cache.values.read(Float.self, count: model.kvLayout.elementCount))
        _ = try? model.step(token: 40, position: 1)
        _ = try? model.step(token: 3, position: 2)
        #expect(model.cache.keys.read(Float.self, count: model.kvLayout.elementCount) == before.0)
        #expect(model.cache.values.read(Float.self, count: model.kvLayout.elementCount) == before.1)
        #expect(model.cachedLength == 1)
    }

    @Test("a weight format with no kernel is refused when the model is built, naming the tensor, wherever in the file it is")
    func unsupportedFormats() throws {
        func refusal(_ weights: ModelWeights) -> String? {
            do {
                _ = try MetalModel(weights: weights, capacity: 4)
                return nil
            } catch let error as MetalError {
                guard case .unsupported(let reason) = error else { return "another MetalError: \(error)" }
                return reason
            } catch {
                return "another error: \(error)"
            }
        }
        let q4 = TinyModelSpec(matrixType: .q4_0)
        let everything = try #require(refusal(try TinyModel(q4).weights()), "a Q4_0 model must be refused")
        #expect(everything.contains("blk.0.") && everything.contains("Q4_0") && everything.contains("M9"), "\(everything)")

        // One tensor of another format, in an otherwise runnable model: each of these is found and named.
        let spec = TinyModelSpec()
        let tiny = TinyModel(spec)
        for name in ["token_embd.weight", "output.weight", "blk.1.ffn_down.weight", "blk.0.attn_v.weight"] {
            let tensor = try #require(tiny.builder.tensors.first { $0.name == name })
            let count = tensor.dims.reduce(1) { $0 * Int($1) }
            let file = try tiny.file { builder in
                builder.editTensor(name) {
                    $0.typeID = GGMLType.q4_0.rawValue
                    $0.data = QuantReference.encodeQ4_0([Float](repeating: 0.25, count: count)).bytes
                }
            }
            let reason = refusal(try ModelWeights(file: file))
            #expect(reason?.contains(name) == true && reason?.contains("Q4_0") == true, "\(name): \(reason ?? "accepted")")
        }
    }

    @Test("a context longer than the attention kernel can hold is refused with the reason, a context of 4,096 is accepted, and zero is invalid")
    func contextLimits() throws {
        let weights = try TinyModel(TinyModelSpec(blocks: 1)).weights()
        #expect(StepEncoder.maximumContext == 4096)
        let model = try MetalModel(weights: weights, capacity: 4096)
        #expect(model.capacity == 4096)
        do {
            _ = try MetalModel(weights: weights, capacity: 4097)
            Issue.record("4097 positions were accepted")
        } catch let error as MetalError {
            guard case .unsupported(let reason) = error else {
                Issue.record("expected an 'unsupported' error, got \(error)")
                return
            }
            #expect(reason.contains("4097") && reason.contains("4096") && reason.contains("threadgroup"), "\(reason)")
        }
        #expect(throws: KVCacheError.self) { try MetalModel(weights: weights, capacity: 0) }
        #expect(throws: KVCacheError.self) { try CPUModel(weights: weights, capacity: 0) }
    }

    // MARK: The first divergence

    /// The weights of `spec`'s model with one tensor taken from the model of another seed: the same shape and format, other values.
    private static func weights(_ spec: TinyModelSpec, replacing name: String) throws -> ModelWeights {
        var other = spec
        other.seed = spec.seed &+ 1000
        let donor = try #require(TinyModel(other).builder.tensors.first { $0.name == name }?.data)
        let file = try TinyModel(spec).file { $0.editTensor(name) { $0.data = donor } }
        return try ModelWeights(file: file)
    }

    @Test("P042 · a wrong tensor is reported at the first capture it can change, and nothing before it is blamed",
          arguments: [
              ("token_embd.weight", "inp_embd"),
              ("blk.0.attn_norm.weight", "attn_norm-0"),
              ("blk.0.attn_q.weight", "Qcur-0"),
              ("blk.0.attn_k.weight", "Kcur-0"),
              ("blk.0.attn_v.weight", "Vcur-0"),
              ("blk.0.attn_output.weight", "ffn_inp-0"),
              ("blk.0.ffn_norm.weight", "ffn_norm-0"),
              ("blk.0.ffn_gate.weight", "ffn_act-0"),
              ("blk.0.ffn_up.weight", "ffn_act-0"),
              ("blk.1.ffn_down.weight", "l_out-1"),
              ("output_norm.weight", "result_norm"),
              ("output.weight", "result_output"),
          ])
    func firstDivergence(tensor: String, capture: String) throws {
        let spec = TinyModelSpec()
        // The oracle gets the wrong tensor and the GPU the right one; the comparison must blame `capture`.
        var cpu = try CPUModel(weights: try Self.weights(spec, replacing: tensor), capacity: 1)
        let gpu = try MetalModel(weights: try TinyModel(spec).weights(), capacity: 1)
        let expected = CaptureLog()
        let actual = CaptureLog()
        _ = try cpu.step(token: 5, position: 0, capture: expected.record)
        _ = try gpu.step(token: 5, position: 0, capture: actual.record)
        let report = try compareCaptures(reference: expected.captures, candidate: actual.captures, tolerance: modelParityTolerance)
        #expect(report.firstDivergence?.name == capture, "\(report.summary)")
        let index = try #require(report.differences.firstIndex { !$0.withinTolerance })
        #expect(report.differences[..<index].allSatisfy { $0.worstRatio < 0.25 }, "everything before it agrees closely")
        #expect(report.firstDivergence?.worstRatio ?? 0 > 10, "and it is not a close call: \(report.firstDivergence?.worstRatio ?? 0)")
    }

    @Test("the model report finds the first divergence over positions and then over the captures of a position, and says where")
    func modelReportAggregates() throws {
        func report(_ ratios: [Double]) -> CaptureReport {
            CaptureReport(differences: ratios.enumerated().map { index, ratio in
                // A one-element capture whose error is `ratio` times the allowance of 1.
                CaptureDifference(
                    name: "c\(index)", reference: [0], candidate: [Float(ratio)], tolerance: CaptureTolerance(absolute: 1, relative: 0))
            })
        }
        // Ratios that are exact in binary, so that equality is meaningful.
        let clean = ModelParityReport(tokens: [1, 2], positions: [report([0.125, 0.25]), report([0.25, 0.5])])
        #expect(clean.isWithinTolerance && clean.firstDivergence == nil && clean.captureCount == 4)
        #expect(clean.worst?.position == 1 && clean.worst?.difference.name == "c1" && clean.worst?.difference.worstRatio == 0.5)
        #expect(clean.summary.contains("all 4 captures of 2 positions are within tolerance") && clean.summary.contains("c1 at position 1"), "\(clean.summary)")

        // Position 0 is fine; at position 1 the capture c0 is slightly over and c1 is far over: the first is the answer.
        let broken = ModelParityReport(tokens: [1, 2, 3], positions: [report([0.5, 0.5]), report([1.5, 8]), report([4, 4])])
        #expect(!broken.isWithinTolerance && broken.firstDivergence?.position == 1 && broken.firstDivergence?.difference.name == "c0")
        #expect(broken.worst?.position == 1 && broken.worst?.difference.name == "c1")
        #expect(broken.summary.hasPrefix("position 1, "), "\(broken.summary)")
        #expect(ModelParityReport(tokens: [], positions: []).summary == "nothing was compared")
    }
}
