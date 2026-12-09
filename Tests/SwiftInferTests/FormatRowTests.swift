// M2 tests, part 3: reading one row of a tensor straight from a GGUF file (plan C1, C2).
//
// The tensor here is built by hand, so every number is known: a Q8_0 expert tensor with dims [64, 3, 2], that is two
// slabs ("experts") of three rows of 64 columns, in which row r has scale r + 1 and every code 1. Its weights all equal
// r + 1, and its dot product with a vector of ones is 64 (r + 1). A reader that mixes up two rows is noticed at once.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M2 · rows of a tensor, read from the file")
struct FormatRowTests {
    private static let name = "blk.0.ffn_up_exps.weight"
    private static let rowBytes = 68                // two blocks of 34 bytes

    private static func slabFile() throws -> (file: GGUFFile, tensor: TensorInfo) {
        var data: [UInt8] = []
        for row in 0..<6 {
            for _ in 0..<2 {
                data += QuantReference.f16Bytes([Float(row + 1)]) + [UInt8](repeating: 1, count: 32)
            }
        }
        var spec = TensorSpec(name, dims: [64, 3, 2], type: .q8_0)
        spec.data = data
        var builder = GGUFBuilder()
        builder.metadata = [.value("general.architecture", .string("test"))]
        builder.tensors = [spec]
        let file = try TestFiles.parse(builder.build().bytes)
        return (file, try #require(file.tensor(named: name)))
    }

    @Test("rows are numbered across slabs: expert e of a [columns, rows, experts] tensor owns rows 3e ..< 3e + 3 (C2)")
    func rowsAcrossSlabs() throws {
        let (file, tensor) = try Self.slabFile()
        #expect(tensor.columns == 64 && tensor.rows == 6 && tensor.rowByteCount == Self.rowBytes)
        // The address arithmetic first, on its own: reading through a wrong range could leave the mapping and crash.
        let ranges = (0..<6).map { tensor.byteRange(ofRow: $0) }
        #expect(ranges == (0..<6).map { $0 * Self.rowBytes ..< ($0 + 1) * Self.rowBytes })
        guard ranges.allSatisfy({ $0.upperBound <= tensor.byteCount }) else { return }

        let ones = [Float](repeating: 1, count: 64)
        for row in 0..<6 {
            #expect(try file.dequantizeRow(row, of: tensor) == [Float](repeating: Float(row + 1), count: 64), "row \(row)")
            #expect(try file.dot(row: row, of: tensor, with: ones) == Float(64 * (row + 1)), "row \(row)")
        }
        // Expert 1, local row 1, is row 4 of the tensor: its weights are 5.
        let expert = 1, rowsPerExpert = 3, local = 1
        #expect(try file.dequantizeRow(expert * rowsPerExpert + local, of: tensor).allSatisfy { $0 == 5 })
    }

    @Test("withRow hands out exactly one row's bytes, from the right place in the file")
    func withRowBytes() throws {
        let (file, tensor) = try Self.slabFile()
        file.withRow(4, of: tensor) { bytes in
            #expect(bytes.count == Self.rowBytes)
            #expect(Array(bytes[0..<2]) == QuantReference.f16Bytes([5]))              // the first block's scale
            #expect(Array(bytes[34..<36]) == QuantReference.f16Bytes([5]))            // the second block's scale
            #expect(bytes[2] == 1 && bytes[33] == 1 && bytes[67] == 1)
        }
        // The bytes are the file's own: the tensor's absolute offset plus the row's position.
        file.withBytes(of: tensor) { all in
            #expect(all.count == 6 * Self.rowBytes)
            #expect(Array(all[4 * Self.rowBytes ..< 4 * Self.rowBytes + 2]) == QuantReference.f16Bytes([5]))
        }
    }

    @Test("a tensor of one dimension is a single row")
    func oneDimensionalTensor() throws {
        var spec = TensorSpec("output_norm.weight", dims: [4], type: .f32)
        spec.data = QuantReference.f32Bytes([0.5, 1.5, -2, 8])
        var builder = GGUFBuilder()
        builder.metadata = [.value("general.architecture", .string("test"))]
        builder.tensors = [spec]
        let file = try TestFiles.parse(builder.build().bytes)
        let tensor = try #require(file.tensor(named: "output_norm.weight"))
        #expect(tensor.rows == 1 && tensor.columns == 4)
        #expect(try file.dequantizeRow(0, of: tensor) == [0.5, 1.5, -2, 8])
        #expect(try file.dot(row: 0, of: tensor, with: [1, 1, 1, 1]) == 8)
    }

    @Test("a tensor whose type has no CPU decoder is refused with a typed error, not decoded wrongly")
    func undecodableTensor() throws {
        var spec = TensorSpec("output.weight", dims: [256, 2], type: .q6_K)
        spec.data = [UInt8](repeating: 0, count: 2 * 210)
        var builder = GGUFBuilder()
        builder.metadata = [.value("general.architecture", .string("test"))]
        builder.tensors = [spec]
        let file = try TestFiles.parse(builder.build().bytes)
        let tensor = try #require(file.tensor(named: "output.weight"))
        #expect(throws: FormatError.unsupported(.q6_K)) { try file.dequantizeRow(1, of: tensor) }
        #expect(throws: FormatError.unsupported(.q6_K)) { try file.dot(row: 0, of: tensor, with: [Float](repeating: 0, count: 256)) }
    }
}
