// M1 tests, part 4: the three pinned model files must reproduce every value of plan section 4.2 exactly.
//
// The expected numbers below were written into the plan on 2026-12-09, from throwaway scripts that read the first
// megabytes of each file, before this reader existed. They are copied from plan Appendix A, not from this reader's
// output, so a parser bug cannot agree with itself.
//
// The OLMoE files are checked through header-only sparse copies (scripts/fetch-models.sh headers ...). That is sound
// because the parser never reads tensor data, and the sparse file has the true size, so the layout invariant
// `dataStart + last tensor end == file size` is checked against the real number.

import Foundation
import Testing
@testable import SwiftInfer

private struct KnownAnswers {
    var model: PinnedModel
    var architecture: String
    var blockCount: Int
    var embeddingLength: Int
    var headCount: Int
    var headCountKV: Int
    var feedForwardLength: Int
    var expertCount: Int?
    var expertUsedCount: Int?
    var contextLength: Int
    var ropeFrequencyBase: Float
    var vocabularySize: Int
    var tokenizerPre: String
    var mergeCount: Int
    var bosID: Int
    var bosText: String
    var eosID: Int
    var eosText: String

    var tensorCount: Int
    var metadataKeyCount: Int?          // nil: the plan did not record it for this file
    var directoryEnd: Int?
    var dataStart: Int
    var histogram: [GGMLType: Int]
    var lastTensorOffset: Int           // `output_norm.weight`, counted from the data start
    var lastTensorColumns: Int
    var tokenEmbedding: (dims: [Int], type: GGMLType)
    var outputWeight: (dims: [Int], type: GGMLType)?     // nil: absent, so the head is tied
    var selected: (name: String, dims: [Int], type: GGMLType, offset: Int?)

    static let smolLM2 = KnownAnswers(
        model: .smolLM2Q8, architecture: "llama", blockCount: 30, embeddingLength: 576, headCount: 9, headCountKV: 3,
        feedForwardLength: 1536, expertCount: nil, expertUsedCount: nil, contextLength: 8192, ropeFrequencyBase: 100_000,
        vocabularySize: 49_152, tokenizerPre: "smollm", mergeCount: 48_900,
        bosID: 1, bosText: "<|im_start|>", eosID: 2, eosText: "<|im_end|>",
        tensorCount: 272, metadataKeyCount: 37, directoryEnd: 1_785_944, dataStart: 1_785_952,
        histogram: [.f32: 61, .q8_0: 211],
        lastTensorOffset: 143_023_104, lastTensorColumns: 576,
        tokenEmbedding: ([576, 49_152], .q8_0), outputWeight: nil,
        selected: ("blk.0.attn_k.weight", [576, 192], .q8_0, nil))

    static let olmoeQ8 = KnownAnswers(
        model: .olmoeQ8, architecture: "olmoe", blockCount: 16, embeddingLength: 2048, headCount: 16, headCountKV: 16,
        feedForwardLength: 1024, expertCount: 64, expertUsedCount: 8, contextLength: 4096, ropeFrequencyBase: 10_000,
        vocabularySize: 50_304, tokenizerPre: "olmo", mergeCount: 50_009,
        bosID: 50_279, bosText: "<|endoftext|>", eosID: 50_279, eosText: "<|endoftext|>",
        tensorCount: 195, metadataKeyCount: 38, directoryEnd: 1_782_235, dataStart: 1_782_240,
        histogram: [.f32: 81, .q8_0: 114],
        lastTensorOffset: 7_358_152_704, lastTensorColumns: 2048,
        tokenEmbedding: ([2048, 50_304], .q8_0), outputWeight: ([2048, 50_304], .q8_0),
        selected: ("blk.0.ffn_gate_exps.weight", [2048, 1024, 64], .q8_0, 252_076_032))

    static let olmoeQ4 = KnownAnswers(
        model: .olmoeQ4, architecture: "olmoe", blockCount: 16, embeddingLength: 2048, headCount: 16, headCountKV: 16,
        feedForwardLength: 1024, expertCount: 64, expertUsedCount: 8, contextLength: 4096, ropeFrequencyBase: 10_000,
        vocabularySize: 50_304, tokenizerPre: "olmo", mergeCount: 50_009,
        bosID: 50_279, bosText: "<|endoftext|>", eosID: 50_279, eosText: "<|endoftext|>",
        tensorCount: 195, metadataKeyCount: nil, directoryEnd: nil, dataStart: 1_782_240,
        histogram: [.f32: 81, .q4_0: 113, .q6_K: 1],
        lastTensorOffset: 3_926_247_424, lastTensorColumns: 2048,
        tokenEmbedding: ([2048, 50_304], .q4_0), outputWeight: ([2048, 50_304], .q6_K),
        selected: ("output.weight", [2048, 50_304], .q6_K, nil))
}

@Suite("M1 · GGUF reader: the pinned model files")
struct GGUFKnownAnswerTests {
    @Test("SmolLM2-135M-Instruct Q8_0 reproduces plan section 4.2",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func smolLM2() throws { try check(.smolLM2) }

    @Test("OLMoE-1B-7B-0924-Instruct Q8_0 reproduces plan section 4.2",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeQ8() throws { try check(.olmoeQ8) }

    @Test("OLMoE-1B-7B-0924-Instruct Q4_0 reproduces plan section 4.2, including its one Q6_K tensor",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ4), ModelFiles.hint(.olmoeQ4)))
    func olmoeQ4() throws { try check(.olmoeQ4) }

    private func check(_ want: KnownAnswers) throws {
        let url = try #require(ModelFiles.url(for: want.model))
        let file = try GGUFFile(path: url.path)

        // The file itself
        #expect(file.file.count == want.model.fileSize, "wrong size: a partial download? run scripts/fetch-models.sh")
        #expect(file.version == 3)
        #expect(file.alignment == 32 && file["general.alignment"] == nil)       // absent, so the default applies
        #expect(file.tensors.count == want.tensorCount)
        if let keys = want.metadataKeyCount { #expect(file.metadata.count == keys) }
        if let end = want.directoryEnd { #expect(file.tensorDirectoryEnd == end) }
        #expect(file.dataStart == want.dataStart)
        #expect(file.dataStart % 32 == 0)

        // Layout invariant of plan 4.2: the tensors fill the file exactly, with no byte left over.
        #expect(file.dataEnd == file.file.count)
        #expect(file.trailingByteCount == 0)

        // Hyperparameters and tokenizer (plan 4.2 rows), through the typed readers.
        let arch = want.architecture
        #expect(file["general.architecture"]?.string == arch)
        #expect(file["\(arch).block_count"]?.integer == want.blockCount)
        #expect(file["\(arch).embedding_length"]?.integer == want.embeddingLength)
        #expect(file["\(arch).attention.head_count"]?.integer == want.headCount)
        #expect(file["\(arch).attention.head_count_kv"]?.integer == want.headCountKV)
        #expect(file["\(arch).feed_forward_length"]?.integer == want.feedForwardLength)
        #expect(file["\(arch).expert_count"]?.integer == want.expertCount)
        #expect(file["\(arch).expert_used_count"]?.integer == want.expertUsedCount)
        #expect(file["\(arch).context_length"]?.integer == want.contextLength)
        #expect(file["\(arch).rope.freq_base"] == .float32(want.ropeFrequencyBase))
        #expect(file["\(arch).attention.layer_norm_rms_epsilon"] == .float32(1e-5))
        #expect(file["tokenizer.ggml.model"]?.string == "gpt2")
        #expect(file["tokenizer.ggml.pre"]?.string == want.tokenizerPre)
        #expect(file["tokenizer.ggml.add_bos_token"]?.boolean == false)
        #expect(file["tokenizer.ggml.bos_token_id"]?.integer == want.bosID)
        #expect(file["tokenizer.ggml.eos_token_id"]?.integer == want.eosID)

        let tokens = try #require(file["tokenizer.ggml.tokens"]?.elements)
        #expect(tokens.count == want.vocabularySize)
        #expect(tokens[want.bosID].string == want.bosText)
        #expect(tokens[want.eosID].string == want.eosText)
        let merges = try #require(file["tokenizer.ggml.merges"]?.elements)
        #expect(merges.count == want.mergeCount)
        // Parallel arrays must agree in length, or the token ids would not line up with their types.
        #expect(file["tokenizer.ggml.token_type"]?.elements?.count == want.vocabularySize)

        // Tensors
        let histogram = Dictionary(grouping: file.tensors, by: \.type).mapValues(\.count)
        #expect(histogram == want.histogram)

        let embedding = try #require(file.tensor(named: "token_embd.weight"))
        #expect(embedding.dims == want.tokenEmbedding.dims)
        #expect(embedding.type == want.tokenEmbedding.type)
        #expect(embedding.offset - file.dataStart == 0)

        if let head = want.outputWeight {
            let output = try #require(file.tensor(named: "output.weight"))
            #expect(output.dims == head.dims)
            #expect(output.type == head.type)
        } else {
            #expect(file.tensor(named: "output.weight") == nil)            // tied head (plan C9)
        }

        let last = try #require(file.tensors.last)
        #expect(last.name == "output_norm.weight")
        #expect(last.offset - file.dataStart == want.lastTensorOffset)
        #expect(last.dims == [want.lastTensorColumns] && last.type == .f32)
        #expect(last.end == file.file.count)

        let selected = try #require(file.tensor(named: want.selected.name))
        #expect(selected.dims == want.selected.dims)
        #expect(selected.type == want.selected.type)
        if let offset = want.selected.offset { #expect(selected.offset - file.dataStart == offset) }

        // Byte counts worked out by hand from the block layout (plan 4.3, C3 and C4).
        switch want.model {
        case .smolLM2Q8:
            #expect(embedding.byteCount == 576 / 32 * 34 * 49_152)            // 612 bytes per row, 49,152 rows
        case .olmoeQ8:
            let experts = try #require(file.tensor(named: "blk.0.ffn_gate_exps.weight"))
            #expect(experts.byteCount == 2048 / 32 * 34 * 1024 * 64)          // 64 experts of 1024 rows of 2048
            #expect(experts.rows == 1024 * 64 && experts.rowByteCount == 2176)
            let router = try #require(file.tensor(named: "blk.0.ffn_gate_inp.weight"))
            #expect(router.dims == [2048, 64] && router.type == .f32)         // plan 4.2: the router is F32
        case .olmoeQ4:
            #expect(embedding.byteCount == 2048 / 32 * 18 * 50_304)
            let head = try #require(file.tensor(named: "output.weight"))
            #expect(head.byteCount == 2048 / 256 * 210 * 50_304)              // Q6_K: 210 bytes per 256 weights
        }
    }

    @Test("a cut anywhere in the first 4 KiB of a real file is a typed error",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func realFileTruncationSweep() throws {
        let source = try #require(ModelFiles.url(for: .smolLM2Q8))
        let prefixLength = 4096
        let prefix = try FileHandle(forReadingFrom: source).read(upToCount: prefixLength) ?? Data()
        #expect(prefix.count == prefixLength)
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("prefix.gguf")
            try prefix.write(to: url)
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            for length in stride(from: prefixLength, through: 0, by: -1) {
                try handle.truncate(atOffset: UInt64(length))
                do {
                    _ = try GGUFFile(path: url.path)
                    Issue.record("a \(length)-byte prefix of a 1.7 MB header parsed")
                } catch is GGUFError {
                    // expected
                } catch {
                    Issue.record("length \(length): untyped error \(error)")
                }
            }
        }
    }
}
