// M9 tests: the Q4_0 OLMoE file and the Q6_K output head (plan C4, C5 and C10; M9's exit that the 3.66 GiB file runs).
//
// The file's matrices are Q4_0 and its output head is the one Q6_K tensor of the mix (C10). The CPU decodes both; the GPU has a
// Q4_0 embedding kernel, Q4_0 GEMVs (dense and expert) and a Q6_K GEMV. The end-to-end test runs the file on both backends and
// requires the same tokens; the block test pins the Q6_K layout against bytes worked out by hand.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M9 · Q4_0 and Q6_K")
struct QuantizedModelTests {
    @Test("Q6_K: a hand-built block decodes to the values its layout says, including the 16-position halves and the int8 scales")
    func q6KBlock() throws {
        // ql = 0, qh = 0, scales = 1, d = 1: every quant is (0 | 0 << 4) - 32 = -32.
        var block = [UInt8](repeating: 0, count: 210)
        for i in 0..<16 { block[192 + i] = 1 }
        block[208] = 0; block[209] = 0x3C                     // half 1.0
        var out = [Float](repeating: 0, count: 256)
        try block.withUnsafeBytes { row in
            try GGMLType.q6_K.dequantize(row: row, columns: 256, into: out.withUnsafeMutableBufferPointer { $0 })
        }
        #expect(out.allSatisfy { $0 == -32 }, "\(out.prefix(4))")

        // One high-2-bit pair set: qh[0] = 3 gives q1 of lane 0 the value (0 | 3<<4) - 32 = 16; every other weight stays -32.
        block[128] = 3
        out = [Float](repeating: 0, count: 256)
        try block.withUnsafeBytes { row in
            try GGMLType.q6_K.dequantize(row: row, columns: 256, into: out.withUnsafeMutableBufferPointer { $0 })
        }
        #expect(out[0] == 16 && out[1] == -32 && out[32] == -32 && out[255] == -32, "\(out.prefix(3))")

        // A different int8 scale on the second group of 16: weight 16 is -32 times 3, weight 0 stays -32 times 1.
        block[128] = 0
        block[192 + 1] = 3
        out = [Float](repeating: 0, count: 256)
        try block.withUnsafeBytes { row in
            try GGMLType.q6_K.dequantize(row: row, columns: 256, into: out.withUnsafeMutableBufferPointer { $0 })
        }
        #expect(out[0] == -32 && out[16] == -96 && out[32] == -32 && out[48] == -32 && out[128] == -32, "\(out.prefix(20))")
    }

    @Test("the Q4_0 OLMoE file loads with its Q4_0 matrices and one Q6_K head, and both backends select the same tokens",
          .enabled(if: ModelFiles.isFull(.olmoeQ4), ModelFiles.fullHint(.olmoeQ4)))
    func q4ModelOnBothBackends() throws {
        let url = try #require(ModelFiles.fullURL(for: .olmoeQ4))
        let file = try GGUFFile(path: url.path)
        let weights = try ModelWeights(file: file)
        #expect(weights.tokenEmbedding.type == .q4_0)
        #expect(weights.outputProjection.type == .q6_K)
        #expect(weights.layers[0].query.type == .q4_0)
        #expect(weights.layers[0].moe?.gateExperts.type == .q4_0)
        let tokenizer = try Tokenizer(file: file)
        let prompt = try tokenizer.encode("The capital of France is", addSpecial: true, parseSpecial: true)
        var cpu = try GenerationSession(backend: try CPUModel(weights: weights, capacity: 64), tokenizer: tokenizer)
        var gpu = try GenerationSession(backend: try MetalModel(weights: weights, capacity: 64), tokenizer: tokenizer)
        let expected = try cpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 16))
        let actual = try gpu.generate(GenerationRequest(promptTokens: prompt, maxNewTokens: 16))
        #expect(actual.tokens == expected.tokens)
        #expect(actual.text == expected.text)
        #expect(!expected.text.isEmpty)
    }
}
