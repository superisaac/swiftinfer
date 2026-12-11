// M7 tests: the mixture of experts on the CPU (course: none; plan sections 4.4, 7.6 and 7.7).
//
// Three kinds of evidence, as for the dense model:
//   - the routing alone, worked out by hand: softmax over every expert, top-k by (probability descending, id ascending), whose
//     weights are the probabilities and not renormalized for olmoe;
//   - a tiny olmoe model against the independent Double reference, which shares no code with the library and implements the
//     recipe from plan 4.4: attention with whole-vector QK-norm and NEOX RoPE, then the router and the selected experts;
//   - the expert slabs: expert e of a 3-D tensor is the same bytes as rows e×width ..< (e+1)×width of the whole tensor (C2).

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M7 · mixture of experts on the CPU")
struct MoETests {
    /// A tiny olmoe: 2 blocks, 16 features, GQA (2 query heads, 1 KV head), 3 experts of 12 hidden features, 2 used.
    static let tiny = TinyModelSpec(
        blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 40, seed: 9,
        experts: 3, expertsUsed: 2, expertFeedForward: 12)

    static let tokens = [3, 7, 1, 9, 4]

    // MARK: Routing by hand

    @Test("the router takes the softmax over every expert, then top-k by probability with ties to the lower id, no renormalization")
    func routingByHand() throws {
        let logits: [Float] = [2, 1, 0, 1]
        let route = try cpuRoute(layer: 0, logits: logits, usedCount: 2, renormalize: false, scale: 1)
        let probabilities = logits.map { Double(exp(Double($0 - 2))) }
        let sum = probabilities.reduce(0, +)
        #expect(route.probabilities.count == 4)
        for index in 0..<4 {
            #expect(abs(Double(route.probabilities[index]) - probabilities[index] / sum) < 1e-6)
        }
        // e^0, e^-1, e^-2, e^-1: experts 0 and 1 (the tie with 3 goes to the lower id 1).
        #expect(route.expertIDs == [0, 1])
        #expect(abs(route.weights[0] - Float(probabilities[0] / sum)) < 1e-6)
        #expect(abs(route.weights[1] - Float(probabilities[1] / sum)) < 1e-6)
        // No renormalization: the two weights do not add up to 1.
        #expect(route.weights.reduce(0, +) < 0.999)

        // Renormalized and scaled, for the architectures that do that.
        let renamed = try cpuRoute(layer: 0, logits: logits, usedCount: 2, renormalize: true, scale: 3)
        #expect(abs(renamed.weights.reduce(0, +) - 3) < 1e-6)
        // A tie among equal logits takes the lowest ids in order.
        let tied = try cpuRoute(layer: 0, logits: [1, 1, 1, 1], usedCount: 2, renormalize: false, scale: 1)
        #expect(tied.expertIDs == [0, 1] && tied.weights == [0.25, 0.25])
        // NaN logits are a typed error, not a route that looks plausible.
        #expect(throws: FormatError.nonFinite(what: "the router logits")) {
            try cpuRoute(layer: 0, logits: [0, .nan], usedCount: 1, renormalize: false, scale: 1)
        }
        #expect(throws: ModelError.invalidValue(key: "expert_used_count", value: "5", reason: "it must be between 1 and 4")) {
            try cpuRoute(layer: 0, logits: logits, usedCount: 5, renormalize: false, scale: 1)
        }
    }

    // MARK: Against the independent reference

    @Test("a tiny olmoe agrees with the independent Double reference at every position: QK-norm, NEOX RoPE, router, top-k, experts",
          arguments: [TinyModelSpec(blocks: 1, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 40, seed: 21,
                                    experts: 2, expertsUsed: 1, expertFeedForward: 12),
                     TinyModelSpec(blocks: 2, embedding: 16, heads: 2, kvHeads: 1, feedForward: 16, vocabulary: 40, seed: 22,
                                   experts: 3, expertsUsed: 2, expertFeedForward: 12),
                     TinyModelSpec(blocks: 2, embedding: 32, heads: 4, kvHeads: 4, feedForward: 32, vocabulary: 40,
                                   matrixType: .q8_0, seed: 23, experts: 4, expertsUsed: 3, expertFeedForward: 32)])
    func tinyMoEMatchesReference(_ spec: TinyModelSpec) throws {
        let model = TinyModel(spec)
        let file = try model.file()
        let weights = try ModelWeights(file: file)
        #expect(weights.config.isMoE && weights.config.expertCount == spec.experts)
        #expect(weights.config.expertUsedCount == spec.expertsUsed)
        let reference = model.reference.logits(tokens: Self.tokens)
        var cpu = try CPUModel(weights: weights, capacity: Self.tokens.count)
        for (position, token) in Self.tokens.enumerated() {
            let actual = try cpu.step(token: token, position: position)
            let expected = reference[position].map(Float.init)
            #expect(actual.count == spec.vocabulary)
            let difference = ErrorMetrics(reference: expected, candidate: actual)
            #expect(difference.maxAbsoluteError < 1e-4, "position \(position): \(difference.maxAbsoluteError)")
            #expect(argmax(actual) == argmax(expected), "position \(position)")
        }
    }

    @Test("the expert slabs are rows of the 3-D tensor: expert e starts at row e × width, and decodes to the same bytes")
    func expertSlabs() throws {
        let file = try TinyModel(Self.tiny).file()
        for name in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let tensor = try #require(file.tensor(named: "blk.0." + name))
            #expect(tensor.dims.count == 3 && tensor.dims[2] == Self.tiny.experts)
            let width = tensor.dims[1]
            for expert in 0..<Self.tiny.experts {
                let slab = tensor.expertSlab(expert)
                #expect(slab.dims == [tensor.dims[0], width])
                #expect(slab.offset == tensor.offset + expert * width * tensor.rowByteCount)
                #expect(slab.byteCount == width * tensor.rowByteCount)
                for row in stride(from: 0, to: width, by: max(1, width / 4)) {
                    let fromSlab = try file.dequantizeRow(row, of: slab)
                    let fromTensor = try file.dequantizeRow(expert * width + row, of: tensor)
                    #expect(fromSlab == fromTensor, "\(name), expert \(expert), row \(row)")
                }
            }
        }
        // The slabs together cover the tensor exactly.
        let tensor = try #require(file.tensor(named: "blk.0.ffn_gate_exps.weight"))
        var covered = Set<Int>()
        for expert in 0..<Self.tiny.experts {
            let slab = tensor.expertSlab(expert)
            covered.formUnion(slab.offset..<slab.end)
        }
        #expect(covered == Set(tensor.offset..<tensor.end))
    }

    @Test("the router is F32 and the expert tensors must have the router's expert count; a mismatch is a typed error")
    func expertTensorChecks() {
        // The router is F32 in the file (Appendix B), and its shape is [embedding, expert_count].
        let tiny = Self.tiny
        expectModelError("wrongTensorShape", "blk.0.ffn_gate_exps.weight") {
            _ = try ModelWeights(file: try TinyModel(tiny).file { $0.editTensor("blk.0.ffn_gate_exps.weight") { tensor in
                tensor.dims = [16, 12, 2]                    // one expert short
            } })
        }
        expectModelError("wrongTensorType", "blk.0.ffn_gate_inp.weight") {
            _ = try ModelWeights(file: try TinyModel(tiny).file { $0.editTensor("blk.0.ffn_gate_inp.weight") { tensor in
                tensor.typeID = GGMLType.f16.rawValue       // the router must stay F32
            } })
        }
        expectModelError("missingTensor", "blk.0.attn_q_norm.weight") {
            _ = try ModelWeights(file: try TinyModel(tiny).file { $0.removeTensor("blk.0.attn_q_norm.weight") })
        }
        expectModelError("missingTensor", "blk.0.ffn_gate_exps.weight") {
            _ = try ModelWeights(file: try TinyModel(tiny).file { $0.removeTensor("blk.0.ffn_gate_exps.weight") })
        }
    }

    @Test("olmoe metadata is validated: the expert counts are required and consistent, and a dense file may not carry them")
    func expertMetadataChecks() throws {
        expectModelError("missingKey", "olmoe.expert_count") {
            _ = try ModelConfig(file: try TinyModel(Self.tiny).file { $0.removeMetadata("olmoe.expert_count") })
        }
        expectModelError("missingKey", "olmoe.expert_used_count") {
            _ = try ModelConfig(file: try TinyModel(Self.tiny).file { $0.removeMetadata("olmoe.expert_used_count") })
        }
        expectModelError("invalidValue", "olmoe.expert_used_count") {
            _ = try ModelConfig(file: try TinyModel(Self.tiny).file {
                $0.setMetadata("olmoe.expert_used_count", .uint32(5))
            })
        }
        expectModelError("unsupportedFeature", "olmoe.expert_weights_norm") {
            _ = try ModelConfig(file: try TinyModel(Self.tiny).file {
                $0.setMetadata("olmoe.expert_weights_norm", .bool(true))
            })
        }
        expectModelError("unsupportedFeature", "llama.expert_count") {
            _ = try ModelConfig(file: try TinyModel(TinyModelSpec()).file {
                $0.setMetadata("llama.expert_count", .uint32(2))
            })
        }
        // The tiny MoE reads what the file says, including the expert width that differs from the dense one.
        let config = try ModelConfig(file: try TinyModel(Self.tiny).file())
        #expect(config.isMoE && config.expertCount == 3 && config.expertUsedCount == 2)
        #expect(config.expertFeedForwardLength == 12 && config.expertWeightsScale == 1)
        #expect(!config.renormalizeExpertWeights)
        #expect(config.spec == .olmoe && config.spec.ropeStyle == .neox && config.spec.qkNorm == .wholeVector)
    }

    @Test("the real OLMoE header gives the plan's per-token traffic: 1.259 GB, of which 53.5 MB of experts for 8 of 64",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeTraffic() throws {
        let file = try GGUFFile(path: try #require(ModelFiles.url(for: .olmoeQ8)).path)
        let weights = try ModelWeights(file: file)
        #expect(weights.config.isMoE)
        #expect(weights.config.expertCount == 64 && weights.config.expertUsedCount == 8)
        #expect(weights.config.expertFeedForwardLength == 1024)
        #expect(weights.config.spec.ropeStyle == .neox && weights.config.spec.qkNorm == .wholeVector)
        #expect(weights.layers.allSatisfy { $0.moe != nil && $0.queryNorm != nil && $0.keyNorm != nil })
        let traffic = weights.trafficModel
        #expect(traffic.kvBytesPerPosition == 256 * 1024)
        // Plan section 10: 16 × (17.8 MB attention + 0.5 MB router + 53.5 MB of 8 experts) + 109.5 MB head.
        #expect(traffic.weightBytes == 1_259_235_456)
        #expect(abs(Double(traffic.weightBytes) / 1e9 - 1.259) < 0.001)
    }

    @Test("M8 · a mixture-of-experts file runs on the Metal backend: one step's logits are the CPU model's")
    func metalRunsMoE() throws {
        let weights = try TinyModel(Self.tiny).weights()
        var cpu = try CPUModel(weights: weights, capacity: 8)
        let gpu = try MetalModel(weights: weights, capacity: 8)
        let expected = try cpu.step(token: 3, position: 0)
        let actual = try gpu.step(token: 3, position: 0)
        #expect(actual.count == expected.count && actual.maxDifference(from: expected) < 1e-4)
        #expect(argmax(actual) == argmax(expected))
    }

    @Test("--trace-moe records every layer's route, with the position, and the histogram counts the selections")
    func trace() throws {
        let file = try TinyModel(Self.tiny).file()
        let weights = try ModelWeights(file: file)
        let capacity = 8
        var traces: [MoERoute] = []
        var model = try CPUModel(weights: weights, capacity: capacity)
        model.onMoE = { traces.append($0) }
        _ = try model.step(token: 3, position: 0)
        _ = try model.step(token: 7, position: 1)
        #expect(traces.count == 2 * Self.tiny.blocks, "one route per layer per token")
        #expect(Set(traces.map(\.position)) == [0, 1])
        #expect(traces.allSatisfy { $0.expertIDs.count == Self.tiny.expertsUsed && $0.probabilities.count == Self.tiny.experts })
        let report = moeTraceReport(traces, config: weights.config)
        #expect(report.contains("position 0, layer 0: experts ["))
        #expect(report.contains("expert usage over \(traces.count) routing decisions"))
        #expect(report.contains("selections"))
        // A dense model's trace flag is refused before any text is written.
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("dense.gguf")
            try Data(TinyModel(TinyModelSpec(vocabulary: 266, seed: 3, includeToyTokenizer: true)).builder.build().bytes)
                .write(to: url)
            var options = GenerateOptions(prompt: "Hi")
            options.maxTokens = 1
            options.traceMoE = true
            #expect(throws: GenerateError.traceWithoutExperts) {
                _ = try runGenerate(path: url.path, options: options) { _ in }
            }
        }
    }
}
