// Test support: a GGUF *writer*, used to build exactly the files the parser tests need, good and bad.
//
// It is deliberately independent of the library's reader (its own byte assembly, its own layout arithmetic), and one
// test compares its output with a hand-assembled byte literal, so a mistake shared by writer and reader cannot hide.

import Foundation
import Testing
@testable import SwiftInfer

/// Little-endian byte assembly.
struct ByteWriter {
    private(set) var bytes: [UInt8] = []

    mutating func integer<T: FixedWidthInteger>(_ value: T) {
        withUnsafeBytes(of: value.littleEndian) { bytes.append(contentsOf: $0) }
    }
    mutating func u8(_ value: UInt8) { bytes.append(value) }
    mutating func u32(_ value: UInt32) { integer(value) }
    mutating func u64(_ value: UInt64) { integer(value) }
    mutating func raw(_ more: [UInt8]) { bytes.append(contentsOf: more) }
    /// GGUF string: 64-bit length, then the bytes.
    mutating func string(_ bytes: [UInt8]) { u64(UInt64(bytes.count)); raw(bytes) }
    mutating func string(_ text: String) { string(Array(text.utf8)) }
    /// Zero bytes up to the next multiple of `alignment`.
    mutating func pad(to alignment: Int) {
        let remainder = bytes.count % alignment
        if remainder != 0 { raw([UInt8](repeating: 0, count: alignment - remainder)) }
    }

    /// The value's bytes without its type id (the type id is written by the caller: in a metadata entry it follows the key).
    mutating func payload(of value: GGUFValue) {
        switch value {
        case .uint8(let v): integer(v)
        case .int8(let v): integer(v)
        case .uint16(let v): integer(v)
        case .int16(let v): integer(v)
        case .uint32(let v): integer(v)
        case .int32(let v): integer(v)
        case .uint64(let v): integer(v)
        case .int64(let v): integer(v)
        case .float32(let v): integer(v.bitPattern)
        case .float64(let v): integer(v.bitPattern)
        case .bool(let v): u8(v ? 1 : 0)
        case .string(let v): string(v)
        case .array(let element, let values):
            u32(element.rawValue)
            u64(UInt64(values.count))
            for item in values { payload(of: item) }
        }
    }
}

enum MetadataEntry {
    case value(String, GGUFValue)
    /// Bytes exactly as given, for what a typed value cannot express: an unknown type id, a boolean of 2, a lying count.
    case raw(key: [UInt8], typeID: UInt32, payload: [UInt8])

    static func raw(_ key: String, typeID: UInt32, payload: [UInt8]) -> MetadataEntry {
        .raw(key: Array(key.utf8), typeID: typeID, payload: payload)
    }
}

struct TensorSpec {
    var name: String
    var dims: [UInt64]
    /// A raw id so that tests can write ids no `GGMLType` has.
    var typeID: UInt32
    /// The offset stored in the directory, counted from the data start. nil: the next aligned position.
    var offset: UInt64?
    /// How many bytes of data to write for this tensor. nil: the size its dims and type imply.
    var dataByteCount: Int?
    /// The data itself. nil: a pattern that differs per tensor, see `pattern(tensor:count:)`.
    var data: [UInt8]?
    /// Written as the dimension count. nil: `dims.count`.
    var declaredDimensionCount: UInt32?

    init(_ name: String, dims: [UInt64], type: GGMLType, offset: UInt64? = nil) {
        self.init(name, dims: dims, typeID: type.rawValue, offset: offset)
    }

    init(_ name: String, dims: [UInt64], typeID: UInt32, offset: UInt64? = nil) {
        self.name = name
        self.dims = dims
        self.typeID = typeID
        self.offset = offset
    }

    /// Bytes the dims and type imply, for the types the tests use. Zero when the arithmetic does not apply.
    var impliedByteCount: Int {
        guard let type = GGMLType(rawValue: typeID), let cols = dims.first, let columns = Int(exactly: cols),
              let rowBytes = type.rowByteCount(columns: columns) else { return 0 }
        let rows = dims.dropFirst().reduce(1) { $0 &* Int(truncatingIfNeeded: $1) }
        return rowBytes &* rows
    }

    /// Content that is different for every tensor and every position, so that a reader looking at the wrong place is noticed.
    static func pattern(tensor index: Int, count: Int) -> [UInt8] {
        (0..<count).map { UInt8(truncatingIfNeeded: (index + 1) &* 37 &+ $0 &* 11) }
    }
}

struct GGUFBuilder {
    var magic: [UInt8] = Array("GGUF".utf8)
    var version: UInt32 = 3
    var metadata: [MetadataEntry] = []
    var tensors: [TensorSpec] = []
    /// The alignment used for padding and for placing tensors.
    var alignment = 32
    /// Write `general.alignment` (as a uint32) even when it equals the default.
    var writeAlignmentKey = false
    /// Written instead of the true counts, to build lies.
    var declaredTensorCount: UInt64?
    var declaredMetadataCount: UInt64?

    struct Image {
        /// Header, metadata, tensor directory and padding: everything before the data section.
        var head: [UInt8]
        var directoryEnd: Int
        var dataStart: Int
        /// Data blocks at absolute file positions.
        var segments: [(offset: Int, bytes: [UInt8])]
        var totalSize: Int

        /// The whole file in memory. Only for small images: gaps are filled with zeros.
        var bytes: [UInt8] {
            var file = head + [UInt8](repeating: 0, count: totalSize - head.count)
            for segment in segments {
                file.replaceSubrange(segment.offset..<segment.offset + segment.bytes.count, with: segment.bytes)
            }
            return file
        }

        /// Writes the file with holes between the blocks, so a tensor at 5 GiB costs a few kilobytes of disk.
        func writeSparse(to url: URL) throws {
            FileManager.default.createFile(atPath: url.path, contents: nil)
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            try handle.write(contentsOf: Data(head))
            for segment in segments {
                try handle.seek(toOffset: UInt64(segment.offset))
                try handle.write(contentsOf: Data(segment.bytes))
            }
            try handle.truncate(atOffset: UInt64(totalSize))
        }
    }

    func build() -> Image {
        var out = ByteWriter()
        out.raw(magic)
        out.u32(version)

        var entries = metadata
        if writeAlignmentKey { entries.append(.value("general.alignment", .uint32(UInt32(alignment)))) }
        out.u64(declaredTensorCount ?? UInt64(tensors.count))
        out.u64(declaredMetadataCount ?? UInt64(entries.count))

        for entry in entries {
            switch entry {
            case .value(let key, let value):
                out.string(key)
                out.u32(value.type.rawValue)
                out.payload(of: value)
            case .raw(let key, let typeID, let payload):
                out.string(key)
                out.u32(typeID)
                out.raw(payload)
            }
        }

        // Place the tensors: each at its explicit offset, or at the next aligned position after the previous one.
        var cursor = 0
        var placements: [(offset: Int, bytes: [UInt8])] = []
        for (index, tensor) in tensors.enumerated() {
            let count = tensor.data?.count ?? tensor.dataByteCount ?? tensor.impliedByteCount
            let offset = tensor.offset ?? UInt64((cursor + alignment - 1) / alignment * alignment)
            // A tensor with no bytes gets no segment: the directory may claim an offset the file never reaches.
            if count > 0, let position = Int(exactly: offset) {
                placements.append((position, tensor.data ?? TensorSpec.pattern(tensor: index, count: count)))
                cursor = max(cursor, position + count)
            }

            out.string(tensor.name)
            out.u32(tensor.declaredDimensionCount ?? UInt32(tensor.dims.count))
            for size in tensor.dims { out.u64(size) }
            out.u32(tensor.typeID)
            out.u64(offset)
        }
        let directoryEnd = out.bytes.count
        out.pad(to: alignment)
        let dataStart = out.bytes.count

        let segments = placements.map { (offset: dataStart + $0.offset, bytes: $0.bytes) }
        let end = segments.map { $0.offset + $0.bytes.count }.max() ?? dataStart
        return Image(head: out.bytes, directoryEnd: directoryEnd, dataStart: dataStart, segments: segments, totalSize: end)
    }

    // MARK: Ready-made files

    /// A small model-shaped file: a few metadata keys, a vocabulary, and four tensors in 1, 2 and 3 dimensions.
    static func sample() -> GGUFBuilder {
        var builder = GGUFBuilder()
        builder.metadata = [
            .value("general.architecture", .string("test")),
            .value("test.block_count", .uint32(2)),
            .value("test.rope.freq_base", .float32(10_000)),
            .value("tokenizer.ggml.tokens", .array(element: .string, values: ["<unk>", "a", "b", "ab"].map { .string($0) })),
            .value("tokenizer.ggml.scores", .array(element: .float32, values: [0, -1, -2, -3].map { .float32($0) })),
        ]
        builder.tensors = [
            TensorSpec("token_embd.weight", dims: [64, 4], type: .q8_0),
            TensorSpec("blk.0.attn_norm.weight", dims: [64], type: .f32),
            TensorSpec("blk.0.ffn_gate_exps.weight", dims: [32, 2, 3], type: .f32),
            TensorSpec("output_norm.weight", dims: [64], type: .f32),
        ]
        return builder
    }

    /// One metadata entry of every value type, including empty and nested arrays and non-ASCII text.
    static func kitchenSink() -> GGUFBuilder {
        var builder = GGUFBuilder()
        builder.metadata = [
            .value("t.u8", .uint8(200)),
            .value("t.i8", .int8(-100)),
            .value("t.u16", .uint16(65_535)),
            .value("t.i16", .int16(-32_768)),
            .value("t.u32", .uint32(4_000_000_000)),
            .value("t.i32", .int32(-2_000_000_000)),
            .value("t.u64", .uint64(.max)),
            .value("t.i64", .int64(.min)),
            .value("t.f32", .float32(1.5)),
            .value("t.f64", .float64(-2.25e-300)),
            .value("t.bool.true", .bool(true)),
            .value("t.bool.false", .bool(false)),
            .value("t.string", .string("héllo, 世界 🙂")),
            .value("t.string.empty", .string("")),
            .value("t.array.string", .array(element: .string, values: [.string("x"), .string(""), .string("🙂")])),
            .value("t.array.f32", .array(element: .float32, values: [.float32(0.5), .float32(-0.0)])),
            .value("t.array.empty", .array(element: .uint32, values: [])),
            .value("t.array.nested", .array(element: .array, values: [
                .array(element: .uint8, values: [.uint8(1), .uint8(2)]),
                .array(element: .uint8, values: []),
            ])),
        ]
        return builder
    }

    /// An array nested `levels` deep, as raw metadata: [[[...[7]...]]].
    static func nestedArray(levels: Int) -> MetadataEntry {
        var payload = ByteWriter()
        for _ in 1..<levels {
            payload.u32(GGUFValueType.array.rawValue)     // element type: array
            payload.u64(1)                                // one element
        }
        payload.u32(GGUFValueType.uint8.rawValue)         // the innermost array holds uint8
        payload.u64(1)
        payload.u8(7)
        return .raw("t.nested", typeID: GGUFValueType.array.rawValue, payload: payload.bytes)
    }
}

enum TestFiles {
    /// Runs `body` with a fresh empty directory and removes it afterwards.
    static func withTemporaryDirectory<Result>(_ body: (URL) throws -> Result) throws -> Result {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("swiftinfer-tests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        return try body(directory)
    }

    /// Writes `bytes` to a temporary file and parses it. The mapping outlives the deleted file, as on any POSIX system.
    static func parse(_ bytes: [UInt8]) throws -> GGUFFile {
        try withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("image.gguf")
            try Data(bytes).write(to: url)
            return try GGUFFile(path: url.path)
        }
    }

    static func parse(_ image: GGUFBuilder.Image) throws -> GGUFFile { try parse(image.bytes) }

    /// The error a file fails with, or nil if it parses. A non-`GGUFError` is a test failure: the parser must only throw its own.
    static func failure(of bytes: [UInt8], sourceLocation: SourceLocation = #_sourceLocation) -> GGUFError? {
        do {
            _ = try parse(bytes)
            return nil
        } catch let error as GGUFError {
            return error
        } catch {
            Issue.record("the parser threw an untyped error: \(error)", sourceLocation: sourceLocation)
            return nil
        }
    }
}

extension GGUFError {
    /// The case without its payload. The switch is exhaustive on purpose: adding a case to `GGUFError` stops the tests
    /// compiling until the corruption matrix is taught about it.
    var caseName: String {
        switch self {
        case .cannotOpen: return "cannotOpen"
        case .emptyFile: return "emptyFile"
        case .notGGUF: return "notGGUF"
        case .bigEndian: return "bigEndian"
        case .unsupportedVersion: return "unsupportedVersion"
        case .truncated: return "truncated"
        case .countTooLarge: return "countTooLarge"
        case .invalidUTF8: return "invalidUTF8"
        case .invalidKey: return "invalidKey"
        case .duplicateKey: return "duplicateKey"
        case .unknownValueType: return "unknownValueType"
        case .invalidBool: return "invalidBool"
        case .nestingTooDeep: return "nestingTooDeep"
        case .invalidAlignment: return "invalidAlignment"
        case .invalidTensorName: return "invalidTensorName"
        case .duplicateTensor: return "duplicateTensor"
        case .invalidDimensionCount: return "invalidDimensionCount"
        case .invalidDimension: return "invalidDimension"
        case .unknownTensorType: return "unknownTensorType"
        case .rowNotBlockMultiple: return "rowNotBlockMultiple"
        case .sizeOverflow: return "sizeOverflow"
        case .misalignedTensor: return "misalignedTensor"
        case .tensorOutOfRange: return "tensorOutOfRange"
        case .tensorsOverlap: return "tensorsOverlap"
        }
    }

    /// Every case name, to prove the matrix reaches each one. Keep in step with `caseName`.
    static let allCaseNames: Set<String> = [
        "cannotOpen", "emptyFile", "notGGUF", "bigEndian", "unsupportedVersion", "truncated", "countTooLarge",
        "invalidUTF8", "invalidKey", "duplicateKey", "unknownValueType", "invalidBool", "nestingTooDeep",
        "invalidAlignment", "invalidTensorName", "duplicateTensor", "invalidDimensionCount", "invalidDimension",
        "unknownTensorType", "rowNotBlockMultiple", "sizeOverflow", "misalignedTensor", "tensorOutOfRange",
        "tensorsOverlap",
    ]
}
