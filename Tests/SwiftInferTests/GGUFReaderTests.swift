// M1 tests, part 1: what the reader returns for valid files.
// The files are built by the test-support writer; GGUFKnownAnswerTests checks the same reader against real models.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M1 · GGUF reader: valid files")
struct GGUFReaderTests {
    /// The smallest interesting file, assembled byte by byte from the format description in docs/gguf.md.
    /// Nothing here goes through the library or the test writer, so it pins both to the spec.
    static let handAssembled: [UInt8] = {
        let header: [UInt8] = [
            0x47, 0x47, 0x55, 0x46,                          // magic "GGUF"
            0x03, 0x00, 0x00, 0x00,                          // version 3
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // tensor_count = 1
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // metadata_count = 1
        ]
        let metadata: [UInt8] = [
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // key length 3
            0x61, 0x2E, 0x62,                                // "a.b"
            0x04, 0x00, 0x00, 0x00,                          // value type 4 = UINT32
            0x07, 0x00, 0x00, 0x00,                          // value 7
        ]
        let tensorInfo: [UInt8] = [
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // name length 1
            0x74,                                            // "t"
            0x02, 0x00, 0x00, 0x00,                          // n_dims = 2
            0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // dims[0] = 32 (the contiguous dimension)
            0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // dims[1] = 2
            0x00, 0x00, 0x00, 0x00,                          // ggml type 0 = F32
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // offset 0 from the data start
        ]
        // 24 + 19 + 41 = 84 bytes so far; the next multiple of 32 is 96, so 12 bytes of padding follow.
        let padding = [UInt8](repeating: 0, count: 12)
        // 32 columns × 2 rows × 4 bytes = 256 bytes of data.
        let data = TensorSpec.pattern(tensor: 0, count: 256)
        return header + metadata + tensorInfo + padding + data
    }()

    @Test("a hand-assembled file parses to the values worked out by hand")
    func handAssembledFileParses() throws {
        let file = try TestFiles.parse(Self.handAssembled)
        #expect(Self.handAssembled.count == 352)
        #expect(file.version == 3)
        #expect(file.alignment == 32)
        #expect(file.metadataKeys == ["a.b"])
        #expect(file["a.b"] == .uint32(7))
        #expect(file.tensorDirectoryEnd == 84)
        #expect(file.dataStart == 96)
        let tensor = try #require(file.tensor(named: "t"))
        #expect(tensor == TensorInfo(name: "t", dims: [32, 2], type: .f32, offset: 96, byteCount: 256, elementCount: 64))
        #expect(tensor.columns == 32 && tensor.rows == 2 && tensor.rowByteCount == 128)
        #expect(file.dataEnd == 352 && file.trailingByteCount == 0)
    }

    @Test("the test writer produces exactly the hand-assembled bytes")
    func writerMatchesHandAssembledFile() {
        var builder = GGUFBuilder()
        builder.metadata = [.value("a.b", .uint32(7))]
        builder.tensors = [TensorSpec("t", dims: [32, 2], type: .f32)]
        #expect(builder.build().bytes == Self.handAssembled)
    }

    @Test("every metadata value type survives a round trip, in file order")
    func metadataRoundTrip() throws {
        let builder = GGUFBuilder.kitchenSink()
        let file = try TestFiles.parse(builder.build().bytes)
        var expectedKeys: [String] = []
        for case .value(let key, let value) in builder.metadata {
            expectedKeys.append(key)
            #expect(file[key] == value, "metadata '\(key)'")
        }
        #expect(file.metadataKeys == expectedKeys)
        #expect(file.metadata.count == expectedKeys.count)
        #expect(file.tensors.isEmpty)
        #expect(file.dataStart % 32 == 0 && file.dataStart >= file.tensorDirectoryEnd)
    }

    @Test("tensor sizes and positions follow the format arithmetic")
    func tensorDirectoryArithmetic() throws {
        let image = GGUFBuilder.sample().build()
        let file = try TestFiles.parse(image.bytes)
        #expect(file.dataStart == image.dataStart && file.dataStart % 32 == 0)
        #expect(file.tensorDirectoryEnd == image.directoryEnd)

        // Hand-computed. Q8_0 packs 32 weights into 34 bytes, so a row of 64 is 68 bytes and four rows are 272.
        // Offsets are rounded up to 32 after every tensor: 272 -> 288, 288 + 256 = 544, 544 + 768 = 1312.
        let expected: [(name: String, dims: [Int], type: GGMLType, relativeOffset: Int, bytes: Int)] = [
            ("token_embd.weight", [64, 4], .q8_0, 0, 272),
            ("blk.0.attn_norm.weight", [64], .f32, 288, 256),
            ("blk.0.ffn_gate_exps.weight", [32, 2, 3], .f32, 544, 768),
            ("output_norm.weight", [64], .f32, 1312, 256),
        ]
        #expect(file.tensors.map(\.name) == expected.map(\.name))
        for (tensor, want) in zip(file.tensors, expected) {
            #expect(tensor.dims == want.dims, "\(want.name) dims")
            #expect(tensor.type == want.type, "\(want.name) type")
            #expect(tensor.offset == file.dataStart + want.relativeOffset, "\(want.name) offset")
            #expect(tensor.byteCount == want.bytes, "\(want.name) bytes")
            #expect(file.tensor(named: want.name) == tensor)
        }
        #expect(file.dataEnd == file.dataStart + 1568)
        #expect(file.trailingByteCount == 0)
        #expect(file.tensor(named: "no.such.tensor") == nil)
    }

    @Test("dims are kept as stored: a 3-D tensor is rows grouped into slabs (plan C1, C2)")
    func dimensionOrder() throws {
        let file = try TestFiles.parse(GGUFBuilder.sample().build().bytes)
        let experts = try #require(file.tensor(named: "blk.0.ffn_gate_exps.weight"))
        #expect(experts.dims == [32, 2, 3])
        #expect(experts.columns == 32)          // dims[0] is the contiguous dimension
        #expect(experts.rows == 6)              // 2 rows per slab × 3 slabs
        #expect(experts.rowByteCount == 128)
        #expect(experts.elementCount == 192)
    }

    @Test("a tensor's bytes are the bytes at its place in the file")
    func tensorBytes() throws {
        let file = try TestFiles.parse(GGUFBuilder.sample().build().bytes)
        for (index, tensor) in file.tensors.enumerated() {
            let actual = file.withBytes(of: tensor) { Array($0) }
            #expect(actual == TensorSpec.pattern(tensor: index, count: tensor.byteCount), "\(tensor.name)")
        }
    }

    @Test("general.alignment moves the data start and every tensor")
    func largerAlignment() throws {
        for alignment in [8, 32, 64, 4096] {
            var builder = GGUFBuilder.sample()
            builder.alignment = alignment
            builder.writeAlignmentKey = true
            let file = try TestFiles.parse(builder.build().bytes)
            #expect(file.alignment == alignment)
            #expect(file.dataStart % alignment == 0)
            for tensor in file.tensors {
                #expect((tensor.offset - file.dataStart) % alignment == 0, "\(tensor.name) at alignment \(alignment)")
            }
            #expect(file.trailingByteCount == 0)
        }
    }

    @Test("tensors that touch end to end are not an overlap")
    func adjacentTensorsAreFine() throws {
        var builder = GGUFBuilder()
        builder.tensors = [
            TensorSpec("a", dims: [32], type: .f32),                  // 128 bytes at 0
            TensorSpec("b", dims: [32], type: .f32, offset: 128),     // starts exactly where "a" ends
        ]
        let file = try TestFiles.parse(builder.build().bytes)
        #expect(file.tensors.map(\.offset) == [file.dataStart, file.dataStart + 128])
    }

    @Test("typed value readers return nil for the wrong type")
    func typedReaders() {
        #expect(GGUFValue.string("x").string == "x")
        #expect(GGUFValue.uint32(5).string == nil)
        #expect(GGUFValue.uint8(5).integer == 5)
        #expect(GGUFValue.int64(-5).integer == -5)
        #expect(GGUFValue.uint64(.max).integer == nil)       // does not fit in Int
        #expect(GGUFValue.bool(true).integer == nil)         // a boolean is not an integer
        #expect(GGUFValue.float32(1.5).float == 1.5)
        #expect(GGUFValue.float64(2.5).float == 2.5)
        #expect(GGUFValue.uint32(1).float == nil)
        #expect(GGUFValue.bool(true).boolean == true)
        #expect(GGUFValue.array(element: .uint8, values: [.uint8(1)]).elements == [.uint8(1)])
        #expect(GGUFValue.string("x").elements == nil)
    }

    @Test("GGMLType: ids, block sizes and row sizes")
    func typeTable() {
        // Block sizes from compiling the real ggml-common.h (plan 4.3, C3 to C5).
        #expect(GGMLType.f32.blockSize == 1 && GGMLType.f32.bytesPerBlock == 4)
        #expect(GGMLType.f16.bytesPerBlock == 2 && GGMLType.bf16.bytesPerBlock == 2)
        #expect(GGMLType.q8_0.blockSize == 32 && GGMLType.q8_0.bytesPerBlock == 34)
        #expect(GGMLType.q4_0.blockSize == 32 && GGMLType.q4_0.bytesPerBlock == 18)
        #expect(GGMLType.q6_K.blockSize == 256 && GGMLType.q6_K.bytesPerBlock == 210)
        #expect(GGMLType.q4_K.blockSize == 256 && GGMLType.q4_K.bytesPerBlock == 144)
        #expect(GGMLType.mxfp4.blockSize == 32 && GGMLType.mxfp4.bytesPerBlock == 17)

        #expect(GGMLType(rawValue: 0) == .f32 && GGMLType(rawValue: 2) == .q4_0 && GGMLType(rawValue: 8) == .q8_0)
        #expect(GGMLType(rawValue: 14) == .q6_K && GGMLType(rawValue: 30) == .bf16 && GGMLType(rawValue: 43) == .f8_e4m3)
        for removed: UInt32 in [4, 5, 31, 32, 33, 36, 37, 38, 44, 1000] {
            #expect(GGMLType(rawValue: removed) == nil, "id \(removed)")
        }

        #expect(Set(GGMLType.allCases.map(\.rawValue)).count == GGMLType.allCases.count)
        #expect(GGMLType.allCases.count == 44 - 8)             // 44 ids, minus the 8 that were removed upstream
        for type in GGMLType.allCases {
            #expect(type.blockSize >= 1 && type.bytesPerBlock >= 1, "\(type.name)")
            #expect(type.rowByteCount(columns: type.blockSize) == type.bytesPerBlock, "\(type.name)")
        }

        #expect(GGMLType.q8_0.name == "Q8_0" && GGMLType.q6_K.name == "Q6_K" && GGMLType.iq2_XXS.name == "IQ2_XXS")
        #expect(GGMLType.q8_0.rowByteCount(columns: 64) == 68)
        #expect(GGMLType.q8_0.rowByteCount(columns: 33) == nil)   // not a whole number of blocks
        #expect(GGMLType.q8_0.rowByteCount(columns: 0) == nil)
        #expect(GGMLType.f64.rowByteCount(columns: 1 << 62) == nil)   // 2^62 × 8 does not fit in an Int
    }
}
