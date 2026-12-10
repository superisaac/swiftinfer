// M4 tests, part 6: binding the tensors of a model by name, and refusing every file that does not fit (P035, P036, plan C1, C9).
//
// Weights are untrusted input. Each check in `ModelWeights` has a test that breaks exactly that check on the tiny model, so a
// check that is deleted or weakened turns a test red: a missing tensor, a transposed matrix, a norm in the wrong format, a
// format with no decoder, a tensor the model does not use, a vocabulary size that disagrees, a NaN in a norm.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · model weights")
struct ModelWeightsTests {
    /// The edit makes the tiny model's file wrong: loading its weights must fail as `kind`, about `subject`.
    private static func expectRefusal(
        _ kind: String, _ subject: String?, spec: TinyModelSpec = TinyModelSpec(),
        sourceLocation: SourceLocation = #_sourceLocation, _ edit: (inout GGUFBuilder) -> Void
    ) {
        expectModelError(kind, subject, sourceLocation: sourceLocation) {
            _ = try ModelWeights(file: try TinyModel(spec).file(edit: edit))
        }
    }

    // MARK: Binding

    @Test("every tensor is found by its name with the shape the configuration implies, and points at its own bytes")
    func binding() throws {
        // A key length of 16 makes q [32, 64] and its output projection [64, 32]: neither is square, so a transposed
        // reading would change the shape (P035: orientation is never inferred from equal dimensions).
        let model = TinyModel(TinyModelSpec(keyLength: 16))
        let weights = try model.weights()
        #expect(weights.layers.count == 2 && weights.vocabularySize == 40 && !weights.outputIsTied)
        #expect(weights.config.queryWidth == 64 && weights.config.keyValueWidth == 32)

        func check(_ tensor: TensorInfo, _ name: String) throws {
            let reference = try #require(model.tensors[name], "\(name) is in the reference")
            #expect(tensor.name == name, "\(name): bound to \(tensor.name)")
            #expect(tensor.dims == reference.dims, "\(name): dims \(tensor.dims) against \(reference.dims)")
            // The bytes it points at are the tensor's own: the first and the last row decode to the reference rows.
            for row in [0, reference.rows - 1] {
                let decoded = try weights.file.dequantizeRow(row, of: tensor)
                #expect(decoded.map(Double.init) == Array(reference.row(row)), "\(name) row \(row)")
            }
        }
        try check(weights.tokenEmbedding, "token_embd.weight")
        try check(weights.outputProjection, "output.weight")
        for (index, layer) in weights.layers.enumerated() {
            let prefix = "blk.\(index)."
            try check(layer.query, prefix + "attn_q.weight")
            try check(layer.key, prefix + "attn_k.weight")
            try check(layer.value, prefix + "attn_v.weight")
            try check(layer.output, prefix + "attn_output.weight")
            let dense = try #require(layer.dense)
            try check(dense.gate, prefix + "ffn_gate.weight")
            try check(dense.up, prefix + "ffn_up.weight")
            try check(dense.down, prefix + "ffn_down.weight")
            #expect(layer.attentionNorm.map(Double.init) == model.tensors[prefix + "attn_norm.weight"]?.values)
            #expect(layer.feedForwardNorm.map(Double.init) == model.tensors[prefix + "ffn_norm.weight"]?.values)
        }
        #expect(weights.outputNorm.map(Double.init) == model.tensors["output_norm.weight"]?.values)
    }

    @Test("the shapes follow the configuration: the first dimension is the contiguous one, and a layer has [in, out] dims")
    func shapes() throws {
        let weights = try TinyModel(TinyModelSpec()).weights()           // E 32, 4 heads of 8, 2 KV heads, FF 64, vocabulary 40
        let layer = weights.layers[0]
        #expect(weights.tokenEmbedding.dims == [32, 40])
        #expect(layer.query.dims == [32, 32] && layer.key.dims == [32, 16] && layer.value.dims == [32, 16] && layer.output.dims == [32, 32])
        let dense = try #require(layer.dense)
        #expect(dense.gate.dims == [32, 64] && dense.up.dims == [32, 64] && dense.down.dims == [64, 32])
        #expect(layer.attentionNorm.count == 32 && layer.feedForwardNorm.count == 32 && weights.outputNorm.count == 32)
    }

    @Test("C9 · a file without output.weight has a tied head: the output matrix is the embedding itself")
    func tiedHead() throws {
        let tied = try TinyModel(TinyModelSpec(tiedHead: true)).weights()
        #expect(tied.outputIsTied)
        #expect(tied.outputProjection == tied.tokenEmbedding)
        #expect(tied.file.tensor(named: "output.weight") == nil)

        let separate = try TinyModel(TinyModelSpec(tiedHead: false)).weights()
        #expect(!separate.outputIsTied && separate.outputProjection.name == "output.weight")
        #expect(separate.outputProjection != separate.tokenEmbedding)
    }

    @Test("C9 · removing output.weight from a file makes the head tied: the file's own layout decides, not a flag")
    func removingTheHead() throws {
        let weights = try ModelWeights(file: try TinyModel(TinyModelSpec(tiedHead: false)).file { $0.removeTensor("output.weight") })
        #expect(weights.outputIsTied)
    }

    @Test("SmolLM2: all 272 tensors bind, the head is tied, and the shapes are those of plan section 4.2",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func smolLM2() throws {
        let url = try #require(ModelFiles.fullURL(for: .smolLM2Q8))
        let file = try GGUFFile(path: url.path)
        let weights = try ModelWeights(file: file)
        #expect(weights.outputIsTied && weights.vocabularySize == 49_152)
        #expect(weights.layers.count == 30)
        #expect(weights.tokenEmbedding.dims == [576, 49_152] && weights.tokenEmbedding.type == .q8_0)
        let layer = try #require(weights.layers.first)
        #expect(layer.query.dims == [576, 576] && layer.key.dims == [576, 192] && layer.value.dims == [576, 192])
        #expect(layer.output.dims == [576, 576])
        let dense = try #require(layer.dense)
        #expect(dense.gate.dims == [576, 1536] && dense.up.dims == [576, 1536] && dense.down.dims == [1536, 576])
        #expect(layer.attentionNorm.count == 576 && weights.outputNorm.count == 576)
        #expect(weights.layers.allSatisfy { $0.attentionNorm.allSatisfy(\.isFinite) && $0.feedForwardNorm.allSatisfy(\.isFinite) })
        // 1 embedding, 1 output norm, and 9 tensors in each of the 30 blocks: every one of the file's 272 is bound.
        #expect(file.tensors.count == 1 + 1 + 9 * 30)
    }

    // MARK: Refusals

    static let requiredTensors = [
        "token_embd.weight", "output_norm.weight", "blk.0.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight",
        "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.1.ffn_norm.weight", "blk.0.ffn_gate.weight", "blk.1.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ]

    @Test("a missing tensor is an error that names it", arguments: ModelWeightsTests.requiredTensors)
    func missingTensor(name: String) {
        Self.expectRefusal("missingTensor", name) { $0.removeTensor(name) }
    }

    @Test("a file with fewer blocks than block_count is missing the first tensor of the first absent block")
    func missingBlock() {
        Self.expectRefusal("missingTensor", "blk.2.attn_norm.weight") { $0.setMetadata("llama.block_count", .uint32(3)) }
    }

    static let matricesWithRoomToTranspose = [
        "blk.0.attn_k.weight", "blk.1.attn_v.weight", "blk.0.ffn_gate.weight", "blk.1.ffn_up.weight", "blk.0.ffn_down.weight",
        "output.weight", "token_embd.weight",
    ]

    @Test("C1 · a matrix with its dims reversed is refused, because the first dimension is the contiguous one",
          arguments: ModelWeightsTests.matricesWithRoomToTranspose)
    func transposedMatrix(name: String) {
        // The bytes stay as they are: only the directory entry changes, so only the dims check can catch it.
        Self.expectRefusal("wrongTensorShape", name) { $0.editTensor(name) { $0.dims.reverse() } }
    }

    @Test("a matrix with the right number of weights in the wrong number of dimensions is refused")
    func wrongDimensionCount() {
        Self.expectRefusal("wrongTensorShape", "blk.0.attn_q.weight") { $0.editTensor("blk.0.attn_q.weight") { $0.dims = [32, 4, 8] } }
        Self.expectRefusal("wrongTensorShape", "blk.1.attn_norm.weight") { $0.editTensor("blk.1.attn_norm.weight") { $0.dims = [16] } }
        Self.expectRefusal("wrongTensorShape", "output_norm.weight") { $0.editTensor("output_norm.weight") { $0.dims = [32, 1] } }
    }

    @Test("a matrix of another size than the configuration implies is refused, and the error shows both shapes")
    func wrongSize() {
        // 8 key/value heads of 8 features would be [32, 64]: the file has [32, 16] for 2 heads.
        Self.expectRefusal("wrongTensorShape", "blk.0.attn_k.weight") { $0.setMetadata("llama.attention.head_count_kv", .uint32(4)) }
        let error = ModelError.wrongTensorShape(name: "blk.0.attn_k.weight", expected: [32, 32], actual: [32, 16])
        #expect(error.description.contains("[32, 32]") && error.description.contains("[32, 16]"))
    }

    @Test("a norm vector must be stored as F32: F16 and Q8_0 norms are refused with the name and the type")
    func normMustBeF32() {
        Self.expectRefusal("wrongTensorType", "blk.0.attn_norm.weight") {
            $0.editTensor("blk.0.attn_norm.weight") {
                $0.typeID = GGMLType.f16.rawValue
                $0.data = QuantReference.f16Bytes([Float](repeating: 1, count: 32))
            }
        }
        Self.expectRefusal("wrongTensorType", "output_norm.weight") {
            $0.editTensor("output_norm.weight") {
                $0.typeID = GGMLType.q8_0.rawValue
                $0.data = QuantReference.encodeQ8_0([Float](repeating: 1, count: 32)).bytes
            }
        }
    }

    @Test("a format with no CPU decoder is refused as unsupported, for a layer matrix, the embedding and the head")
    func unsupportedFormat() {
        for name in ["blk.1.attn_q.weight", "token_embd.weight", "output.weight", "blk.0.ffn_down.weight"] {
            Self.expectRefusal("unsupportedTensorType", name) {
                $0.editTensor(name) {
                    $0.typeID = GGMLType.q5_0.rawValue
                    $0.data = nil                                // the pattern the builder writes for the size Q5_0 implies
                }
            }
        }
    }

    @Test("a tensor that the model does not use is an error, because llama.cpp would apply it: a bias, a table of RoPE frequencies")
    func unexpectedTensor() {
        for name in ["blk.0.attn_q.bias", "rope_freqs.weight", "blk.1.ffn_gate_inp.weight", "token_types.weight"] {
            Self.expectRefusal("unexpectedTensor", name) { $0.tensors.append(TensorSpec(name, dims: [32], type: .f32)) }
        }
    }

    @Test("a model with more blocks in the file than block_count names the first tensor of the extra block")
    func extraBlock() {
        Self.expectRefusal("unexpectedTensor", "blk.2.attn_norm.weight", spec: TinyModelSpec(blocks: 3)) {
            $0.setMetadata("llama.block_count", .uint32(2))
        }
    }

    @Test("when several tensors are left over, the first in file order is the one named")
    func firstLeftover() {
        let first = TensorSpec("zzz.first", dims: [32], type: .f32), second = TensorSpec("aaa.second", dims: [32], type: .f32)
        Self.expectRefusal("unexpectedTensor", "zzz.first") { $0.tensors += [first, second] }
        Self.expectRefusal("unexpectedTensor", "aaa.second") { $0.tensors += [second, first] }
    }

    @Test("vocab_size, when the file states it, must equal the number of rows of the embedding matrix")
    func vocabularySize() throws {
        let matching = try ModelWeights(file: try TinyModel(TinyModelSpec()).file { $0.setMetadata("llama.vocab_size", .uint32(40)) })
        #expect(matching.vocabularySize == 40)
        Self.expectRefusal("invalidValue", "llama.vocab_size") { $0.setMetadata("llama.vocab_size", .uint32(41)) }
        Self.expectRefusal("wrongType", "llama.vocab_size") { $0.setMetadata("llama.vocab_size", .string("40")) }
    }

    @Test("a norm weight with a NaN or an infinity is refused, in the output norm and in a block")
    func nonFiniteNorm() {
        for (name, bad) in [("output_norm.weight", Float.nan), ("blk.1.ffn_norm.weight", Float.infinity), ("blk.0.attn_norm.weight", -Float.infinity)] {
            Self.expectRefusal("nonFiniteValues", name) {
                $0.editTensor(name) { $0.data = QuantReference.f32Bytes([1, 1, bad] + [Float](repeating: 1, count: 29)) }
            }
        }
    }

    @Test("the vocabulary size comes from the embedding, so a model with another vocabulary still binds")
    func vocabularyFromEmbedding() throws {
        for size in [8, 40, 300] {
            #expect(try TinyModel(TinyModelSpec(vocabulary: size)).weights().vocabularySize == size)
        }
    }

    @Test("the mapping outlives the temporary file the weights were read from")
    func mappingOutlivesFile() throws {
        // `TinyModel.file` writes to a temporary file, parses it and deletes it; the weights must still decode afterwards.
        let model = TinyModel(TinyModelSpec())
        let weights = try model.weights()
        let row = try weights.file.dequantizeRow(3, of: weights.tokenEmbedding)
        #expect(row.map(Double.init) == Array(try #require(model.tensors["token_embd.weight"]).row(3)))
    }
}
