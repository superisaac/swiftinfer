// M4 tests, part 5: the model configuration that is read from GGUF metadata (P035, P036, plan section 7.4).
//
// Two kinds of test. The tiny model's file has known hyperparameters, so every field can be checked against what was written.
// Then every way a file can be wrong is made on purpose: a missing key, a key of the wrong type, an impossible value, a feature
// the engine does not implement. Each must be refused with an error that names the key, because a configuration that is
// quietly defaulted gives fluent text that is slightly wrong, and nothing downstream can tell (plan 7.4).

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · model configuration")
struct ModelConfigTests {
    /// The tiny model's configuration after `edit` changed what its file says.
    private static func config(_ spec: TinyModelSpec = TinyModelSpec(), _ edit: (inout GGUFBuilder) -> Void = { _ in }) throws -> ModelConfig {
        try ModelConfig(file: try TinyModel(spec).file(edit: edit))
    }

    /// The edit makes the file wrong: it must be refused as `kind`, about `subject`. A configuration that loads is a failure.
    private static func expectRefusal(
        _ kind: String, _ subject: String?, spec: TinyModelSpec = TinyModelSpec(),
        sourceLocation: SourceLocation = #_sourceLocation, _ edit: (inout GGUFBuilder) -> Void
    ) {
        expectModelError(kind, subject, sourceLocation: sourceLocation) { _ = try config(spec, edit) }
    }

    // MARK: What the file says

    @Test("the tiny model's configuration has the fields its file states, and the derived widths follow from them")
    func tinyModel() throws {
        let config = try Self.config()
        #expect(config.spec == .llama && config.architecture == "llama")
        #expect(config.blockCount == 2 && config.contextLength == 64)
        #expect(config.embeddingLength == 32 && config.feedForwardLength == 64)
        #expect(config.headCount == 4 && config.headCountKV == 2 && config.headDimension == 8)
        #expect(config.rmsEpsilon == 1e-5 && config.ropeFrequencyBase == 10_000)
        #expect(config.ropeDimensionCount == 8, "rope.dimension_count is absent: the whole head rotates")
        #expect(config.queryWidth == 32 && config.keyValueWidth == 16 && config.groupSize == 2)
    }

    @Test("SmolLM2: the configuration recorded from the real file in plan section 4.2",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2() throws {
        let url = try #require(ModelFiles.url(for: .smolLM2Q8))
        let config = try ModelConfig(file: try GGUFFile(path: url.path))
        #expect(config.blockCount == 30 && config.embeddingLength == 576 && config.feedForwardLength == 1536)
        #expect(config.headCount == 9 && config.headCountKV == 3 && config.headDimension == 64 && config.groupSize == 3)
        #expect(config.contextLength == 8192 && config.ropeFrequencyBase == 100_000)
        #expect(config.ropeDimensionCount == 64, "the file says 64 rotary dimensions, the whole head")
        #expect(config.rmsEpsilon == 1e-5)
        #expect(config.queryWidth == 576 && config.keyValueWidth == 192)
    }

    @Test("without attention.head_count_kv the model has plain multi-head attention: one key/value head per query head")
    func headCountKVDefault() throws {
        let config = try Self.config { $0.removeMetadata("llama.attention.head_count_kv") }
        #expect(config.headCountKV == 4 && config.groupSize == 1 && config.keyValueWidth == config.queryWidth)
    }

    @Test("attention.key_length sets the head dimension, and then the widths no longer equal the embedding width")
    func keyLength() throws {
        let config = try Self.config(TinyModelSpec(keyLength: 16))
        #expect(config.headDimension == 16 && config.queryWidth == 64 && config.keyValueWidth == 32)
        #expect(config.ropeDimensionCount == 16)
    }

    @Test("rope.dimension_count is how many features of a head rotate: even, and at most the head dimension")
    func ropeDimensionCount() throws {
        #expect(try Self.config(TinyModelSpec(ropeDimensions: 4)).ropeDimensionCount == 4)
        #expect(try Self.config(TinyModelSpec(ropeDimensions: 8)).ropeDimensionCount == 8)
        for bad: UInt32 in [0, 3, 10] {
            Self.expectRefusal("invalidValue", "llama.rope.dimension_count") { $0.setMetadata("llama.rope.dimension_count", .uint32(bad)) }
        }
    }

    @Test("attention.value_length may repeat the head dimension, but values of another width are refused")
    func valueLength() throws {
        _ = try Self.config { $0.setMetadata("llama.attention.value_length", .uint32(8)) }
        Self.expectRefusal("unsupportedFeature", "llama.attention.value_length") { $0.setMetadata("llama.attention.value_length", .uint32(16)) }
    }

    @Test("the epsilon and the RoPE base are read as stored: a float64 is as good as a float32")
    func floatWidths() throws {
        let config = try Self.config {
            $0.setMetadata("llama.attention.layer_norm_rms_epsilon", .float64(1e-6))
            $0.setMetadata("llama.rope.freq_base", .float64(500_000))
        }
        #expect(config.rmsEpsilon == Float(1e-6) && config.ropeFrequencyBase == 500_000)
    }

    @Test("a context of 2^31 positions is accepted and one more is not: the bound is on what a hostile file can claim")
    func contextBound() throws {
        let top = try Self.config { $0.setMetadata("llama.context_length", .uint64(1 << 31)) }
        #expect(top.contextLength == 1 << 31)
        Self.expectRefusal("invalidValue", "llama.context_length") { $0.setMetadata("llama.context_length", .uint64((1 << 31) + 1)) }
    }

    // MARK: Required keys

    static let requiredKeys = [
        "general.architecture", "llama.block_count", "llama.context_length", "llama.embedding_length", "llama.feed_forward_length",
        "llama.attention.head_count", "llama.attention.layer_norm_rms_epsilon", "llama.rope.freq_base",
    ]

    @Test("a missing required key is an error that names it, never a default (plan 7.4)", arguments: ModelConfigTests.requiredKeys)
    func missingKey(key: String) {
        Self.expectRefusal("missingKey", key) { $0.removeMetadata(key) }
    }

    @Test("a required key of the wrong type is a wrongType error: text for a count, an integer for the epsilon")
    func wrongTypes() {
        Self.expectRefusal("wrongType", "general.architecture") { $0.setMetadata("general.architecture", .uint32(1)) }
        for key in ["block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv"] {
            Self.expectRefusal("wrongType", "llama." + key) { $0.setMetadata("llama." + key, .string("2")) }
        }
        Self.expectRefusal("wrongType", "llama.attention.layer_norm_rms_epsilon") { $0.setMetadata("llama.attention.layer_norm_rms_epsilon", .uint32(1)) }
        Self.expectRefusal("wrongType", "llama.rope.freq_base") { $0.setMetadata("llama.rope.freq_base", .uint32(10_000)) }
        Self.expectRefusal("wrongType", "llama.rope.freq_base") { $0.setMetadata("llama.rope.freq_base", .string("10000")) }
    }

    // MARK: Impossible values

    @Test("counts that are zero, negative or absurdly large are invalidValue errors that name the key")
    func invalidCounts() {
        for key in ["block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv"] {
            Self.expectRefusal("invalidValue", "llama." + key) { $0.setMetadata("llama." + key, .uint32(0)) }
            Self.expectRefusal("invalidValue", "llama." + key) { $0.setMetadata("llama." + key, .int32(-3)) }
            Self.expectRefusal("invalidValue", "llama." + key) { $0.setMetadata("llama." + key, .uint32(1 << 30)) }
        }
    }

    @Test("the epsilon must be a small positive number, and the RoPE base a finite number above 1")
    func invalidFloats() {
        for bad: Float in [0, 1, -1e-5, 5, .nan, .infinity] {
            Self.expectRefusal("invalidValue", "llama.attention.layer_norm_rms_epsilon") {
                $0.setMetadata("llama.attention.layer_norm_rms_epsilon", .float32(bad))
            }
        }
        for bad: Float in [1, 0.5, 0, -10_000, .nan, .infinity] {
            Self.expectRefusal("invalidValue", "llama.rope.freq_base") { $0.setMetadata("llama.rope.freq_base", .float32(bad)) }
        }
    }

    @Test("the key/value heads must divide the query heads evenly, or the grouping of GQA (C13) has no meaning")
    func headGrouping() throws {
        for bad: UInt32 in [3, 8] {
            Self.expectRefusal("invalidValue", "llama.attention.head_count_kv") { $0.setMetadata("llama.attention.head_count_kv", .uint32(bad)) }
        }
        let multiQuery = try Self.config { $0.setMetadata("llama.attention.head_count_kv", .uint32(1)) }
        #expect(multiQuery.groupSize == 4, "one key/value head shared by all four query heads is legal")
    }

    @Test("the head dimension must be a whole number, and even, because RoPE rotates pairs")
    func headDimension() {
        // 30 features cannot be split between 4 heads.
        Self.expectRefusal("invalidValue", "llama.embedding_length") { $0.setMetadata("llama.embedding_length", .uint32(30)) }
        // 28 / 4 = 7 and an explicit key_length of 7 are both odd.
        Self.expectRefusal("invalidValue", "llama.attention.key_length") { $0.setMetadata("llama.embedding_length", .uint32(28)) }
        Self.expectRefusal("invalidValue", "llama.attention.key_length") { $0.setMetadata("llama.attention.key_length", .uint32(7)) }
    }

    // MARK: Architecture

    @Test("an architecture this build does not implement is refused, and the error lists what is supported")
    func unsupportedArchitecture() {
        do {
            _ = try Self.config { $0.setMetadata("general.architecture", .string("mamba")) }
            Issue.record("an unknown architecture was accepted")
        } catch ModelError.unsupportedArchitecture(let name, let supported) {
            #expect(name == "mamba" && supported.contains("llama"))
            #expect(ModelError.unsupportedArchitecture(name, supported: supported).description.contains("llama"))
        } catch {
            Issue.record("expected unsupportedArchitecture, got \(error)")
        }
    }

    @Test("C6 · the llama spec rotates adjacent pairs, and the architecture is looked up by its exact name")
    func llamaSpec() throws {
        #expect(try ArchSpec.named("llama") == .llama)
        #expect(ArchSpec.llama.ropeStyle == .norm && ArchSpec.llama.name == "llama")
        #expect(ArchSpec.supported.map(\.name).contains("llama"))
        for wrong in ["Llama", "llama2", "", " llama"] {
            #expect(throws: ModelError.self) { try ArchSpec.named(wrong) }
        }
    }

    // MARK: Features that change the computation

    @Test("a key that changes the computation and that this engine does not implement is refused, whatever its value",
          arguments: ["logit_scale", "residual_scale", "embedding_scale", "attention.scale", "attn_logit_softcapping", "final_logit_softcapping"])
    func unsupportedKeys(suffix: String) {
        for value: Float in [1, 2.5] {
            Self.expectRefusal("unsupportedFeature", "llama." + suffix) { $0.setMetadata("llama." + suffix, .float32(value)) }
        }
    }

    @Test("RoPE scaling: 'none' and a factor of 1 mean no scaling and are accepted; any real scaling is refused")
    func ropeScaling() throws {
        _ = try Self.config {
            $0.setMetadata("llama.rope.scaling.type", .string("none"))
            $0.setMetadata("llama.rope.scaling.factor", .float32(1))
        }
        for kind in ["linear", "yarn", "longrope"] {
            Self.expectRefusal("unsupportedFeature", "llama.rope.scaling.type") { $0.setMetadata("llama.rope.scaling.type", .string(kind)) }
        }
        Self.expectRefusal("unsupportedFeature", "llama.rope.scaling.factor") { $0.setMetadata("llama.rope.scaling.factor", .float32(2)) }
        Self.expectRefusal("wrongType", "llama.rope.scaling.type") { $0.setMetadata("llama.rope.scaling.type", .uint32(1)) }
        Self.expectRefusal("wrongType", "llama.rope.scaling.factor") { $0.setMetadata("llama.rope.scaling.factor", .string("1")) }
    }

    @Test("every refusal reads as a sentence that names the key and says what to do or why")
    func messages() {
        let samples: [ModelError] = [
            .missingKey("llama.block_count"),
            .wrongType(key: "llama.block_count", expected: "an integer"),
            .invalidValue(key: "llama.rope.freq_base", value: "1.0", reason: "it must be a finite number above 1"),
            .unsupportedArchitecture("mamba", supported: ["llama"]),
            .unsupportedFeature(key: "llama.logit_scale", detail: "scales the output logits"),
            .missingTensor("blk.0.attn_q.weight"),
            .wrongTensorShape(name: "blk.0.attn_k.weight", expected: [32, 16], actual: [16, 32]),
            .wrongTensorType(name: "output_norm.weight", expected: "F32", actual: .f16),
            .unsupportedTensorType(name: "blk.0.attn_q.weight", type: .q5_0),
            .unexpectedTensor("blk.0.attn_q.bias"),
            .nonFiniteValues(tensor: "output_norm.weight"),
            .vocabularyMismatch(tokenizer: 266, embedding: 100),
            .invalidToken(-1, vocabularySize: 40),
        ]
        for error in samples {
            #expect(!error.description.isEmpty)
            if let subject = error.subject { #expect(error.description.contains(subject), "'\(error)' should name \(subject)") }
        }
    }
}
