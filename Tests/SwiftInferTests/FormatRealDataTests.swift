// M2 tests, part 5: the decoders on the pinned model files (plan Appendix A).
//
// Fixtures and round trips prove the decoders against what we think the formats are. This file checks them against
// what the formats actually are: bytes written by llama.cpp's quantizer, read back by ours. Three checks:
//
//   1. Q8_0 identity. Decode a row of the SmolLM2 file, quantize the result again with a transliteration of llama.cpp's
//      own quantizer, and the bytes must be the file's bytes. A wrong sign, scale or byte order would not survive this.
//   2. Q4_0 against Q8_0. The two OLMoE files hold the same checkpoint at two precisions, so one token's embedding row
//      decoded from each must be nearly the same vector. With the real nibble layout it is; with the course's
//      adjacent-pair layout it is unrelated. This is plan C4 settled on real data, not only on a hand-made fixture.
//   3. Structure. Scales are finite, every Q4_0 weight is within 8 |d|, F32 tensors are finite.
//
// The OLMoE files are used through their header-only copies: the first 128 rows of `token_embd.weight` lie inside the
// 2 MiB that `scripts/fetch-models.sh headers` keeps. The SmolLM2 checks need the complete file.
//
// By default about a dozen rows spread over each tensor are checked. `SWIFTINFER_EXHAUSTIVE=1` checks every row.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M2 · tensor formats: real model files")
struct FormatRealDataTests {
    private static let exhaustive = ProcessInfo.processInfo.environment["SWIFTINFER_EXHAUSTIVE"] == "1"

    /// First, last and evenly spread rows; every row when exhaustive.
    private static func sampledRows(_ rows: Int) -> [Int] {
        if exhaustive { return Array(0..<rows) }
        let step = max(1, rows / 12)
        return Array(Set(Swift.stride(from: 0, to: rows, by: step)).union([rows - 1])).sorted()
    }

    private static func open(_ model: PinnedModel, complete: Bool = false) throws -> GGUFFile {
        let url = try #require(complete ? ModelFiles.fullURL(for: model) : ModelFiles.url(for: model))
        return try GGUFFile(path: url.path)
    }

    private static func bytes(of row: Int, in tensor: TensorInfo, of file: GGUFFile) -> [UInt8] {
        file.withRow(row, of: tensor) { Array($0) }
    }

    /// Four bytes at a time, least significant first: what a Float32 is made of, read without the library.
    private static func littleEndianWords(_ bytes: [UInt8]) -> [UInt32] {
        var words: [UInt32] = []
        for start in Swift.stride(from: 0, to: bytes.count, by: 4) {
            var word: UInt32 = 0
            for offset in 0..<4 { word |= UInt32(bytes[start + offset]) << UInt32(8 * offset) }
            words.append(word)
        }
        return words
    }

    // MARK: SmolLM2 (Q8_0)

    @Test("SmolLM2: rows of every Q8_0 tensor decode like the reference decoder and re-quantize to the file's own bytes",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func smolLM2Q8Identity() throws {
        let file = try Self.open(.smolLM2Q8, complete: true)
        var checked = 0, blocks = 0
        var problems: [String] = []
        for tensor in file.tensors where tensor.type == .q8_0 {
            for row in Self.sampledRows(tensor.rows) {
                let original = Self.bytes(of: row, in: tensor, of: file)
                let decoded = try file.dequantizeRow(row, of: tensor)
                if decoded.map(Double.init) != QuantReference.decodeQ8_0(original) {
                    problems.append("\(tensor.name) row \(row): differs from the reference decoder")
                }
                // The reference encoder traps on a NaN: a broken decoder must be reported, not crash the run.
                guard decoded.allSatisfy({ $0.isFinite }) else {
                    problems.append("\(tensor.name) row \(row): decoded to a NaN or an infinity")
                    continue
                }
                if QuantReference.encodeQ8_0(decoded).bytes != original {
                    problems.append("\(tensor.name) row \(row): quantizing the decoded row gives other bytes")
                }
                checked += 1
                blocks += tensor.columns / 32
            }
        }
        print("M2 measurement: SmolLM2 Q8_0 identity checked \(checked) rows, \(blocks) blocks, \(problems.count) problems (exhaustive: \(Self.exhaustive))")
        #expect(problems.isEmpty, "\(problems.count) of \(checked) rows disagree, for example \(problems.prefix(4))")
        #expect(checked >= 211, "only \(checked) rows were looked at")
    }

    @Test("SmolLM2: the F32 tensors are finite and decode to exactly the stored floats",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func smolLM2F32() throws {
        let file = try Self.open(.smolLM2Q8, complete: true)
        var count = 0
        for tensor in file.tensors where tensor.type == .f32 {
            for row in 0..<tensor.rows {
                let values = try file.dequantizeRow(row, of: tensor)
                #expect(values.allSatisfy { $0.isFinite }, "\(tensor.name)")
                #expect(values.map(\.bitPattern) == Self.littleEndianWords(Self.bytes(of: row, in: tensor, of: file)), "\(tensor.name)")
            }
            count += 1
        }
        #expect(count == 61)
    }

    @Test("SmolLM2: the fused dot of real rows agrees with decode-then-multiply",
          .enabled(if: ModelFiles.isFull(.smolLM2Q8), ModelFiles.fullHint(.smolLM2Q8)))
    func smolLM2Dot() throws {
        let file = try Self.open(.smolLM2Q8, complete: true)
        var generator = SplitMix64(seed: 0xD0D)
        for (name, row) in [("token_embd.weight", 1234), ("blk.0.attn_q.weight", 0), ("blk.7.ffn_down.weight", 575), ("blk.29.ffn_up.weight", 1535)] {
            let tensor = try #require(file.tensor(named: name))
            let x = generator.gaussianVector(count: tensor.columns)
            let fused = try file.dot(row: row, of: tensor, with: x)
            let staged = try file.dequantizeRow(row, of: tensor)
            var expected = 0.0, magnitude = 0.0
            for (weight, value) in zip(staged, x) {
                expected += Double(weight) * Double(value)
                magnitude += abs(Double(weight) * Double(value))
            }
            #expect(abs(Double(fused) - expected) <= 1e-6 * magnitude, "\(name) row \(row)")
            #expect(magnitude > 0, "\(name) row \(row) is all zeros: the check proves nothing")
        }
    }

    // MARK: OLMoE (Q8_0 and Q4_0 of the same checkpoint)

    private static let embeddingRows = 128

    @Test("OLMoE: the Q4_0 and Q8_0 embedding of the same token agree under the real nibble layout, and not under adjacent pairs",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8) && ModelFiles.isAvailable(.olmoeQ4),
                   "needs both OLMoE files; header copies are enough: scripts/fetch-models.sh headers olmoe-q8 olmoe-q4"))
    func olmoeLayoutOnRealData() throws {
        let q8 = try Self.open(.olmoeQ8), q4 = try Self.open(.olmoeQ4)
        let t8 = try #require(q8.tensor(named: "token_embd.weight"))
        let t4 = try #require(q4.tensor(named: "token_embd.weight"))
        #expect(t8.type == .q8_0 && t4.type == .q4_0 && t8.dims == t4.dims)

        var zeroRows: [Int] = []
        var realCosines: [Double] = [], adjacentCosines: [Double] = [], realRMSE: [Double] = []
        for row in 0..<Self.embeddingRows {
            let fine = try q8.dequantizeRow(row, of: t8)
            let coarse = try q4.dequantizeRow(row, of: t4)
            if fine.allSatisfy({ $0 == 0 }) {
                // Some tokens have an embedding of exactly zero (rows 0 and 126 of this file). Both precisions must say so;
                // such a row says nothing about the layout, because zero decodes to zero under any nibble order.
                zeroRows.append(row)
                #expect(coarse.allSatisfy { $0 == 0 }, "row \(row) is zero at 8 bits but not at 4")
                continue
            }
            let adjacent = QuantReference.decodeQ4_0AsAdjacentPairs(Self.bytes(of: row, in: t4, of: q4)).map(Float.init)
            let right = ErrorMetrics(reference: fine, candidate: coarse)
            realCosines.append(right.cosine)
            realRMSE.append(right.rmse)
            adjacentCosines.append(abs(ErrorMetrics(reference: fine, candidate: adjacent).cosine))
        }
        let lowestReal = realCosines.min() ?? 0, highestAdjacent = adjacentCosines.max() ?? 1
        print("M2 measurement: OLMoE embedding rows 0..<\(Self.embeddingRows): zero rows \(zeroRows); \(realCosines.count) compared; "
              + "cosine with the real layout: lowest \(lowestReal), mean \(realCosines.reduce(0, +) / Double(max(realCosines.count, 1))); "
              + "|cosine| with adjacent pairs: highest \(highestAdjacent), mean \(adjacentCosines.reduce(0, +) / Double(max(adjacentCosines.count, 1))); "
              + "largest rmse \(realRMSE.max() ?? 0)")
        #expect(realCosines.count >= 100, "only \(realCosines.count) rows carry information")
        #expect(lowestReal > 0.98, "the real layout gives cosine \(lowestReal)")
        #expect(highestAdjacent < 0.5, "the adjacent-pair layout gives |cosine| \(highestAdjacent): this data cannot tell the layouts apart")
    }

    @Test("OLMoE Q4_0: scales are finite, every weight is within 8|d|, and the decoder matches the reference",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ4), ModelFiles.hint(.olmoeQ4)))
    func olmoeQ4Structure() throws {
        let file = try Self.open(.olmoeQ4)
        let tensor = try #require(file.tensor(named: "token_embd.weight"))
        for row in 0..<Self.embeddingRows {
            let original = Self.bytes(of: row, in: tensor, of: file)
            let decoded = try file.dequantizeRow(row, of: tensor)
            #expect(decoded.map(Double.init) == QuantReference.decodeQ4_0(original), "row \(row)")
            for block in 0..<tensor.columns / 32 {
                let at = block * 18
                let scale = Double(Float16(bitPattern: UInt16(original[at]) | UInt16(original[at + 1]) << 8))
                #expect(scale.isFinite, "row \(row) block \(block)")
                let limit = 8 * abs(scale)
                #expect(decoded[block * 32..<(block + 1) * 32].allSatisfy { abs(Double($0)) <= limit }, "row \(row) block \(block)")
            }
        }
    }

    @Test("OLMoE Q8_0: rows decode like the reference decoder and re-quantize to the file's own bytes",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ8), ModelFiles.hint(.olmoeQ8)))
    func olmoeQ8Identity() throws {
        let file = try Self.open(.olmoeQ8)
        let tensor = try #require(file.tensor(named: "token_embd.weight"))
        for row in 0..<Self.embeddingRows {
            let original = Self.bytes(of: row, in: tensor, of: file)
            let decoded = try file.dequantizeRow(row, of: tensor)
            #expect(decoded.map(Double.init) == QuantReference.decodeQ8_0(original), "row \(row)")
            guard decoded.allSatisfy({ $0.isFinite }) else { continue }       // the line above has already failed
            #expect(QuantReference.encodeQ8_0(decoded).bytes == original, "row \(row)")
        }
    }

    @Test("M9 · OLMoE Q4_0: every tensor now has a CPU decoder, including the one Q6_K output head of the mix (C10)",
          .enabled(if: ModelFiles.isAvailable(.olmoeQ4), ModelFiles.hint(.olmoeQ4)))
    func olmoeQ4Complete() throws {
        let file = try Self.open(.olmoeQ4)
        let missing = file.tensors.filter { !$0.type.hasCPUDecoder }
        #expect(missing.isEmpty)
        #expect(file.tensors.filter { $0.type == .q6_K }.map(\.name) == ["output.weight"])
    }
}
