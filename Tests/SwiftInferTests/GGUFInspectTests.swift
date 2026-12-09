// M1 tests, part 5: `swiftinfer inspect`. The report is the supported form of the plan's header probes,
// so its content is tested the same way: known files in, known lines out.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M1 · inspect")
struct GGUFInspectTests {
    /// A small llama-shaped file with a tied head (no output.weight) and two quantization formats.
    private static func tinyModel(name: String = "Tiny") -> GGUFBuilder {
        var builder = GGUFBuilder()
        builder.metadata = [
            .value("general.architecture", .string("llama")),
            .value("general.name", .string(name)),
            .value("general.file_type", .uint32(2)),
            .value("llama.block_count", .uint32(2)),
            .value("llama.embedding_length", .uint32(64)),
            .value("llama.attention.head_count", .uint32(4)),
            .value("llama.attention.head_count_kv", .uint32(2)),
            .value("llama.feed_forward_length", .uint32(128)),
            .value("llama.context_length", .uint32(256)),
            .value("llama.rope.freq_base", .float32(10_000)),
            .value("llama.attention.layer_norm_rms_epsilon", .float32(1e-5)),
            .value("tokenizer.ggml.model", .string("gpt2")),
            .value("tokenizer.ggml.pre", .string("smollm")),
            .value("tokenizer.ggml.tokens", .array(element: .string, values: ["<unk>", "<s>", "</s>", "a"].map { .string($0) })),
            .value("tokenizer.ggml.merges", .array(element: .string, values: [.string("a b")])),
            .value("tokenizer.ggml.bos_token_id", .uint32(1)),
            .value("tokenizer.ggml.eos_token_id", .uint32(2)),
            .value("tokenizer.ggml.add_bos_token", .bool(false)),
            .value("tokenizer.chat_template", .string("{{ messages }}")),
        ]
        builder.tensors = [
            TensorSpec("token_embd.weight", dims: [64, 4], type: .q4_0),
            TensorSpec("blk.0.attn_q.weight", dims: [64, 64], type: .q4_0),
            TensorSpec("blk.1.attn_q.weight", dims: [64, 64], type: .q4_0),
            TensorSpec("blk.0.ffn_down.weight", dims: [256, 2], type: .q6_K),
            TensorSpec("output_norm.weight", dims: [64], type: .f32),
        ]
        return builder
    }

    private func report(_ builder: GGUFBuilder, options: InspectOptions = InspectOptions()) throws -> String {
        inspectReport(of: try TestFiles.parse(builder.build().bytes), options: options)
    }

    /// The report line that mentions `needle`, or "" if none does.
    private func line(_ report: String, containing needle: String) -> String {
        report.split(separator: "\n", omittingEmptySubsequences: false).first { $0.contains(needle) }.map(String.init) ?? ""
    }

    @Test("the report states the header, hyperparameters, tokenizer and tensor summary")
    func summarySections() throws {
        let text = try report(Self.tinyModel())
        #expect(line(text, containing: "architecture").hasSuffix("llama"))
        #expect(line(text, containing: "blocks").hasSuffix("2"))
        #expect(line(text, containing: "embedding width").hasSuffix("64"))
        #expect(line(text, containing: "attention heads").hasSuffix("4 query heads, 2 key/value heads, head dimension 16"))
        #expect(line(text, containing: "feed-forward width").hasSuffix("128"))
        #expect(line(text, containing: "context length").hasSuffix("256"))
        #expect(line(text, containing: "rope").hasSuffix("frequency base 10000"))
        #expect(line(text, containing: "rms epsilon").hasSuffix("1e-05"))
        #expect(line(text, containing: "file type tag").contains("never from this tag"))
        #expect(line(text, containing: "model / pre-tokenizer").hasSuffix("gpt2 / smollm"))
        #expect(line(text, containing: "vocabulary").hasSuffix("4 tokens"))
        #expect(line(text, containing: "BOS token").hasSuffix("1 '<s>'"))
        #expect(line(text, containing: "EOS token").hasSuffix("2 '</s>'"))
        #expect(line(text, containing: "chat template").contains("present"))
        #expect(line(text, containing: "format").hasSuffix("GGUF version 3, alignment 32 (default)"))
        #expect(line(text, containing: "header").hasSuffix("19 metadata keys, 5 tensors"))
        #expect(text.contains("Tensors: 5"))
        #expect(line(text, containing: "Q4_0  ").contains("3 tensors"))
        #expect(line(text, containing: "Q6_K  ").contains("1 tensor,"))
    }

    @Test("blocks that differ only in their number share one table line")
    func groupedTable() throws {
        let text = try report(Self.tinyModel())
        let grouped = line(text, containing: "blk.*.attn_q.weight")
        #expect(grouped.contains("Q4_0") && grouped.contains("[64, 64]") && grouped.contains("2,304") && grouped.hasSuffix("  2"))
        #expect(!text.contains("blk.0.attn_q.weight"), "the grouped table must not list single blocks")
    }

    @Test("--tensors lists every tensor with its size and absolute offset")
    func fullTable() throws {
        let builder = Self.tinyModel()
        let file = try TestFiles.parse(builder.build().bytes)
        let text = inspectReport(of: file, options: InspectOptions(listAllTensors: true))
        for tensor in file.tensors {
            let row = line(text, containing: tensor.name)
            #expect(row.contains(groupedDigits(tensor.offset)) && row.contains(groupedDigits(tensor.byteCount)), "\(tensor.name)")
        }
        #expect(text.contains("blk.1.attn_q.weight"))
    }

    @Test("--metadata lists every key in file order, with array previews")
    func metadataListing() throws {
        let text = try report(Self.tinyModel(), options: InspectOptions(listMetadata: true))
        #expect(text.contains("general.architecture = \"llama\""))
        #expect(text.contains("llama.rope.freq_base = 10000"))
        #expect(text.contains("tokenizer.ggml.tokens = array of string [4]: \"<unk>\", \"<s>\", \"</s>\", ..."))
        let first = try #require(text.range(of: "general.architecture ="))
        let last = try #require(text.range(of: "tokenizer.chat_template ="))
        #expect(first.lowerBound < last.lowerBound)
    }

    @Test("it warns about a tied head and about mixed quantization, naming the odd tensor")
    func warningsAreSpecific() throws {
        let text = try report(Self.tinyModel())
        #expect(text.contains("no output.weight: the output head is tied to token_embd.weight"))
        #expect(text.contains("2 quantization formats (3 × Q4_0, 1 × Q6_K)"))
        #expect(text.contains("Minority: blk.0.ffn_down.weight"))
    }

    @Test("it warns about formats this build cannot decode, naming the tensors only when there are few")
    func undecodableFormats() throws {
        let text = try report(Self.tinyModel())
        #expect(text.contains("this build cannot decode Q6_K × 1: blk.0.ffn_down.weight, so the model cannot be run yet"))

        var builder = Self.tinyModel()
        builder.tensors = (0..<4).map { TensorSpec("blk.\($0).ffn_down.weight", dims: [256, 2], type: .q6_K) } + [
            TensorSpec("blk.0.attn_q.weight", dims: [256, 2], type: .q4_K),
            TensorSpec("token_embd.weight", dims: [64, 4], type: .q8_0),
        ]
        // Types are listed in id order, tensors are named only when three or fewer share a type.
        #expect(try report(builder).contains("this build cannot decode Q4_K × 1: blk.0.attn_q.weight; Q6_K × 4, so the model cannot be run yet"))
    }

    @Test("a file with an output head and one quantization format has no warnings")
    func noWarnings() throws {
        var builder = Self.tinyModel()
        builder.tensors = [
            TensorSpec("token_embd.weight", dims: [64, 4], type: .q8_0),
            TensorSpec("output.weight", dims: [64, 4], type: .q8_0),
            TensorSpec("blk.0.ffn_gate_inp.weight", dims: [64, 8], type: .f32),      // a router stays F32 by design
            TensorSpec("output_norm.weight", dims: [64], type: .f32),
        ]
        #expect(try report(builder).contains("Warnings: none"))
    }

    @Test("bytes after the last tensor are reported")
    func trailingBytes() throws {
        var image = Self.tinyModel().build().bytes
        image.append(contentsOf: [UInt8](repeating: 0, count: 40))
        let text = inspectReport(of: try TestFiles.parse(image))
        #expect(text.contains("40 bytes follow the last tensor"))
    }

    @Test("control characters in a hostile file are escaped, never printed raw")
    func terminalEscapesAreNeutralized() throws {
        var builder = Self.tinyModel(name: "evil\u{1B}[2J\u{7}name")
        builder.tensors.append(TensorSpec("bad\u{1B}[31mname", dims: [32], type: .f32))
        let text = try report(builder, options: InspectOptions(listAllTensors: true, listMetadata: true))
        #expect(!text.unicodeScalars.contains { $0.value == 0x1B || $0.value == 0x07 }, "a raw control character reached the output")
        #expect(text.contains("evil\\u{1B}[2J\\u{7}name"))
        #expect(text.contains("bad\\u{1B}[31mname"))
    }

    @Test("a real model's report agrees with plan section 4.2",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func realModel() throws {
        let url = try #require(ModelFiles.url(for: .smolLM2Q8))
        let text = try inspectReport(path: url.path)
        #expect(line(text, containing: "header").hasSuffix("37 metadata keys, 272 tensors"))
        #expect(line(text, containing: "layout").hasSuffix("directory ends at byte 1,785,944, data starts at byte 1,785,952"))
        #expect(line(text, containing: "attention heads").hasSuffix("9 query heads, 3 key/value heads, head dimension 64"))
        #expect(line(text, containing: "vocabulary").hasSuffix("49,152 tokens"))
        #expect(line(text, containing: "merges").hasSuffix("48,900"))
        #expect(line(text, containing: "F32  ").contains("61 tensors") && line(text, containing: "Q8_0  ").contains("211 tensors"))
        #expect(text.contains("the output head is tied to token_embd.weight"))
        #expect(line(text, containing: "parse time").hasSuffix("ms"))
    }
}
