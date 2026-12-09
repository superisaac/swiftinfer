// M1 tests, part 2: the corruption matrix (plan section 8, layer 1; course P036).
//
// Rule under test: bytes from a file are untrusted. Whatever is wrong with them, the parser throws a GGUFError;
// it never traps, never reads outside the file, and never returns a half-valid result.

import Foundation
import Testing
@testable import SwiftInfer

/// One damaged file and the error it must produce.
struct Corruption: Sendable, CustomTestStringConvertible {
    let name: String
    let expected: String
    let bytes: [UInt8]
    var testDescription: String { name }
}

extension Corruption {
    private static func file(_ tweak: (inout GGUFBuilder) -> Void) -> [UInt8] {
        var builder = GGUFBuilder.sample()
        tweak(&builder)
        return builder.build().bytes
    }

    /// A good file with some bytes replaced.
    private static func patched(_ bytes: [UInt8], at offset: Int, with replacement: [UInt8]) -> [UInt8] {
        var copy = bytes
        copy.replaceSubrange(offset..<offset + replacement.count, with: replacement)
        return copy
    }

    private static func little<T: FixedWidthInteger>(_ value: T) -> [UInt8] {
        var writer = ByteWriter()
        writer.integer(value)
        return writer.bytes
    }

    private static func rawArray(element: UInt32, count: UInt64, items: [UInt8] = []) -> [UInt8] {
        little(element) + little(count) + items
    }

    /// Header field positions in every GGUF file: magic 0, version 4, tensor_count 8, metadata_count 16.
    static let all: [Corruption] = {
        let good = GGUFBuilder.sample().build().bytes
        let afterHeader = good.count - 24
        var cases: [Corruption] = []
        func add(_ name: String, _ expected: String, _ bytes: [UInt8]) { cases.append(Corruption(name: name, expected: expected, bytes: bytes)) }

        // The preamble
        add("magic is 'GGML'", "notGGUF", patched(good, at: 0, with: Array("GGML".utf8)))
        add("an HTML error page saved as .gguf", "notGGUF", Array("<!DOCTYPE html><html><body>404</body></html>".utf8))
        add("a Git LFS pointer saved as .gguf", "notGGUF", Array("version https://git-lfs.github.com/spec/v1\n".utf8))
        add("file ends inside the magic", "truncated", Array("GGU".utf8))
        add("file is only the magic", "truncated", Array("GGUF".utf8))
        add("big-endian version 3", "bigEndian", patched(good, at: 4, with: [0, 0, 0, 3]))
        add("version 2", "unsupportedVersion", patched(good, at: 4, with: little(UInt32(2))))
        add("version 0", "unsupportedVersion", patched(good, at: 4, with: little(UInt32(0))))
        add("version 4", "unsupportedVersion", patched(good, at: 4, with: little(UInt32(4))))
        add("version 0xDEADBEEF", "unsupportedVersion", patched(good, at: 4, with: little(UInt32(0xDEAD_BEEF))))

        // Counts that the rest of the file cannot hold
        add("tensor count is 2^64 - 1", "countTooLarge", patched(good, at: 8, with: little(UInt64.max)))
        add("metadata count is 2^64 - 1", "countTooLarge", patched(good, at: 16, with: little(UInt64.max)))
        add("tensor count is 2^40", "countTooLarge", patched(good, at: 8, with: little(UInt64(1) << 40)))
        add("tensor count one above what the bytes can hold", "countTooLarge",
            patched(good, at: 8, with: little(UInt64(afterHeader / 24 + 1))))
        add("metadata count one above what the bytes can hold", "countTooLarge",
            patched(good, at: 16, with: little(UInt64(afterHeader / 13 + 1))))

        // Metadata
        add("key of 65,536 bytes", "countTooLarge", file { $0.metadata.append(.value(String(repeating: "k", count: 65_536), .uint8(1))) })
        add("empty key", "invalidKey", file { $0.metadata.append(.value("", .uint8(1))) })
        add("key that is not UTF-8", "invalidUTF8", file { $0.metadata.append(.raw(key: [0xFF, 0xFE], typeID: 0, payload: [1])) })
        add("the same key twice", "duplicateKey", file { $0.metadata.append(.value("test.block_count", .uint32(3))) })
        add("value type 99", "unknownValueType", file { $0.metadata.append(.raw("t.x", typeID: 99, payload: [0])) })
        add("boolean byte 2", "invalidBool", file { $0.metadata.append(.raw("t.b", typeID: 7, payload: [2])) })
        add("array of element type 99", "unknownValueType",
            file { $0.metadata.append(.raw("t.a", typeID: 9, payload: rawArray(element: 99, count: 0))) })
        add("array claiming 2^40 elements", "countTooLarge",
            file { $0.metadata.append(.raw("t.a", typeID: 9, payload: rawArray(element: 0, count: 1 << 40, items: [1, 2, 3]))) })
        add("array of strings claiming 2^60 elements", "countTooLarge",
            file { $0.metadata.append(.raw("t.a", typeID: 9, payload: rawArray(element: 8, count: 1 << 60))) })
        add("array one element above the 2^24 cap", "countTooLarge",
            file { $0.metadata.append(.raw("t.a", typeID: 9, payload: rawArray(element: 0, count: (1 << 24) + 1, items: [UInt8](repeating: 0, count: (1 << 24) + 1)))) })
        add("string claiming 2^62 bytes", "countTooLarge", file { $0.metadata.append(.raw("t.s", typeID: 8, payload: little(UInt64(1) << 62))) })
        add("string value that is not UTF-8", "invalidUTF8",
            file { $0.metadata.append(.raw("t.s", typeID: 8, payload: little(UInt64(2)) + [0xC3, 0x28])) })
        add("arrays nested five deep", "nestingTooDeep", file { $0.metadata.append(GGUFBuilder.nestedArray(levels: 5)) })
        add("alignment stored as uint64", "invalidAlignment", file { $0.metadata.append(.value("general.alignment", .uint64(32))) })
        add("alignment 0", "invalidAlignment", file { $0.metadata.append(.value("general.alignment", .uint32(0))) })
        add("alignment 12", "invalidAlignment", file { $0.metadata.append(.value("general.alignment", .uint32(12))) })

        // The tensor directory
        let norm: (String, [UInt64], GGMLType) -> TensorSpec = { TensorSpec($0, dims: $1, type: $2) }
        add("tensor name of 65 bytes", "countTooLarge", file { $0.tensors.append(norm(String(repeating: "n", count: 65), [32], .f32)) })
        add("empty tensor name", "invalidTensorName", file { $0.tensors.append(norm("", [32], .f32)) })
        add("the same tensor name twice", "duplicateTensor", file { $0.tensors.append(norm("output_norm.weight", [32], .f32)) })
        add("zero dimensions", "invalidDimensionCount", file { $0.tensors.append(norm("z", [], .f32)) })
        add("five dimensions", "invalidDimensionCount", file { $0.tensors.append(norm("z", [1, 1, 1, 1, 1], .f32)) })
        add("a dimension of 0", "invalidDimension", file { $0.tensors.append(norm("z", [32, 0], .f32)) })
        add("a dimension of 2^63", "invalidDimension", file { $0.tensors.append(norm("z", [UInt64(1) << 63], .f32)) })
        add("removed ggml type id 4", "unknownTensorType", file { $0.tensors.append(TensorSpec("z", dims: [32], typeID: 4)) })
        add("ggml type id 44 (one past the table)", "unknownTensorType", file { $0.tensors.append(TensorSpec("z", dims: [32], typeID: 44)) })
        add("ggml type id 0xFFFFFFFF", "unknownTensorType", file { $0.tensors.append(TensorSpec("z", dims: [32], typeID: .max)) })
        add("33 columns of Q8_0 (blocks of 32)", "rowNotBlockMultiple", file { $0.tensors.append(norm("z", [33], .q8_0)) })
        add("255 columns of Q6_K (blocks of 256)", "rowNotBlockMultiple", file { $0.tensors.append(norm("z", [255, 2], .q6_K)) })
        add("element count overflows 64 bits", "sizeOverflow", file { $0.tensors.append(norm("z", [UInt64(1) << 62, 4], .f32)) })
        add("byte count overflows 64 bits", "sizeOverflow", file { $0.tensors.append(norm("z", [UInt64(1) << 62], .f64)) })

        // Positions
        func placed(_ offset: UInt64, bytes: Int? = nil) -> (inout GGUFBuilder) -> Void {
            { builder in
                var tensor = norm("z", [32], .f32)
                tensor.offset = offset
                tensor.dataByteCount = bytes
                builder.tensors.append(tensor)
            }
        }
        add("offset 8 with alignment 32", "misalignedTensor", file(placed(8, bytes: 0)))
        add("offset 1 GiB, past the end of the file", "tensorOutOfRange", file(placed(1 << 30, bytes: 0)))
        add("offset so large that adding it overflows", "tensorOutOfRange", file(placed(UInt64.max - 31, bytes: 0)))
        add("last tensor's data cut off by one byte", "tensorOutOfRange", file { $0.tensors[$0.tensors.count - 1].dataByteCount = 255 })
        add("two tensors at the same offset", "tensorsOverlap", file {
            $0.tensors.append(TensorSpec("a", dims: [32], type: .f32, offset: 4096))
            $0.tensors.append(TensorSpec("b", dims: [32], type: .f32, offset: 4096))
        })
        add("a tensor starting inside another", "tensorsOverlap", file {
            $0.tensors.append(TensorSpec("a", dims: [64], type: .f32, offset: 4096))       // 256 bytes
            $0.tensors.append(TensorSpec("b", dims: [32], type: .f32, offset: 4096 + 128))
        })

        // The file ends between the tensor directory and the data section
        let image = GGUFBuilder.sample().build()
        if image.dataStart - image.directoryEnd >= 2 {
            add("file ends inside the padding before the data", "truncated", Array(good.prefix(image.directoryEnd + 1)))
        }
        return cases
    }()
}

@Suite("M1 · GGUF reader: corruption matrix")
struct GGUFCorruptionTests {
    @Test("the sample file the corruptions start from is valid, and its padding is long enough to cut inside")
    func baseFileIsValid() throws {
        let image = GGUFBuilder.sample().build()
        _ = try TestFiles.parse(image.bytes)
        #expect(image.dataStart - image.directoryEnd >= 2, "the 'ends inside the padding' case needs at least 2 padding bytes")
    }

    @Test("a damaged file fails with the expected typed error and a readable message", arguments: Corruption.all)
    func corruption(_ corruption: Corruption) {
        let error = TestFiles.failure(of: corruption.bytes)
        #expect(error?.caseName == corruption.expected, "got: \(error.map(String.init(describing:)) ?? "no error")")
        #expect(error.map { !$0.description.isEmpty } ?? false)
    }

    @Test("the matrix reaches every GGUFError case")
    func matrixIsComplete() {
        // cannotOpen and emptyFile are about the file system rather than the bytes; they are tested below.
        let reached = Set(Corruption.all.map(\.expected)).union(["cannotOpen", "emptyFile"])
        #expect(reached == GGUFError.allCaseNames, "missing: \(GGUFError.allCaseNames.subtracting(reached).sorted())")
    }

    @Test("a path that is missing, a directory, or an empty file fails with a typed error")
    func fileSystemErrors() throws {
        try TestFiles.withTemporaryDirectory { directory in
            let missing: String = directory.appendingPathComponent("missing.gguf").path
            if case .cannotOpen(let path, let reason)? = openFailure(missing) {
                #expect(path == missing && !reason.isEmpty)
            } else {
                Issue.record("expected cannotOpen for a missing file")
            }

            let directoryPath: String = directory.path
            if case .cannotOpen(_, let reason)? = openFailure(directoryPath) {
                #expect(reason == "not a regular file")
            } else {
                Issue.record("expected cannotOpen for a directory")
            }

            let empty: String = directory.appendingPathComponent("empty.gguf").path
            FileManager.default.createFile(atPath: empty, contents: Data())
            if case .emptyFile(let path)? = openFailure(empty) {
                #expect(path == empty)
            } else {
                Issue.record("expected emptyFile")
            }
        }
    }

    /// The error opening `path` fails with, or nil if it opens.
    private func openFailure(_ path: String) -> GGUFError? {
        do {
            _ = try GGUFFile(path: path)
            return nil
        } catch let error as GGUFError {
            return error
        } catch {
            Issue.record("the parser threw an untyped error: \(error)")
            return nil
        }
    }

    // MARK: Exact boundaries

    @Test("a count exactly at the bound is believed until the bytes run out; one above is rejected up front")
    func countBoundary() {
        let good = GGUFBuilder.sample().build().bytes
        let remaining = good.count - 24
        var atBound = good
        atBound.replaceSubrange(8..<16, with: withUnsafeBytes(of: UInt64(remaining / 24).littleEndian) { Array($0) })
        // At the bound the count passes the sanity check. The real entries then run out and the parser trips over
        // whatever bytes come next, which is some other error, but not a complaint about the tensor count itself.
        if case .countTooLarge(let what, _, _)? = TestFiles.failure(of: atBound) {
            #expect(what != "tensor count")
        }
        var aboveBound = good
        aboveBound.replaceSubrange(8..<16, with: withUnsafeBytes(of: UInt64(remaining / 24 + 1).littleEndian) { Array($0) })
        if case .countTooLarge(_, let count, let limit)? = TestFiles.failure(of: aboveBound) {
            #expect(count == UInt64(remaining / 24 + 1) && limit == UInt64(remaining / 24))
        } else {
            Issue.record("expected countTooLarge above the bound")
        }
    }

    @Test("limits are inclusive: 65,535-byte keys, 64-byte tensor names and four levels of nesting are valid")
    func limitsAreInclusive() throws {
        var builder = GGUFBuilder.sample()
        let longKey = String(repeating: "k", count: 65_535)
        let longName = String(repeating: "n", count: 64)
        builder.metadata.append(.value(longKey, .uint8(1)))
        builder.metadata.append(GGUFBuilder.nestedArray(levels: 4))
        builder.tensors.append(TensorSpec(longName, dims: [32], type: .f32))
        let file = try TestFiles.parse(builder.build().bytes)
        #expect(file[longKey] == .uint8(1))
        #expect(file.tensor(named: longName) != nil)
        #expect(file["t.nested"] != nil)
    }

    @Test("an overlap error names the two tensors, in file-position order")
    func overlapNamesBothTensors() {
        var builder = GGUFBuilder()
        builder.tensors = [
            TensorSpec("later", dims: [32], type: .f32, offset: 64),     // 64 to 192
            TensorSpec("earlier", dims: [32], type: .f32, offset: 0),    // 0 to 128: overlaps "later"
        ]
        #expect(TestFiles.failure(of: builder.build().bytes) == .tensorsOverlap(first: "earlier", second: "later"))
    }

    @Test("error messages carry the names and numbers a person needs")
    func messagesAreSpecific() {
        let good = GGUFBuilder.sample().build().bytes
        let cut = Array(good.dropLast())       // a download that stopped one byte early
        let message = TestFiles.failure(of: cut).map(String.init(describing:)) ?? ""
        #expect(message.contains("output_norm.weight"), "\(message)")
        #expect(message.contains("would end at byte \(good.count)"), "\(message)")
        #expect(message.contains("\(good.count - 1)-byte file"), "\(message)")
        let html = TestFiles.failure(of: Array("<!DOCTYPE html>".utf8)).map(String.init(describing:)) ?? ""
        #expect(html.contains("3C 21 44 4F ('<!DO')"), "\(html)")
    }

    // MARK: Never trap

    @Test("a file cut at any byte fails with a typed error; only the whole file parses")
    func truncationSweep() throws {
        let full = GGUFBuilder.sample().build().bytes
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("cut.gguf")
            try Data(full).write(to: url)
            let handle = try FileHandle(forWritingTo: url)
            defer { try? handle.close() }
            var parsedLengths: [Int] = []
            // Shrinking one byte at a time re-uses a single file. Length 0 is the empty-file error.
            for length in stride(from: full.count, through: 0, by: -1) {
                try handle.truncate(atOffset: UInt64(length))
                do {
                    _ = try GGUFFile(path: url.path)
                    parsedLengths.append(length)
                } catch is GGUFError {
                    // expected: a typed error
                } catch {
                    Issue.record("length \(length): untyped error \(error)")
                }
            }
            #expect(parsedLengths == [full.count])
        }
    }

    @Test("changing any single header byte gives either a valid file or a typed error, never a crash")
    func byteMutationSweep() throws {
        let image = GGUFBuilder.sample().build()
        let full = image.bytes
        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("mutated.gguf")
            try Data(full).write(to: url)
            let handle = try FileHandle(forUpdating: url)
            defer { try? handle.close() }
            var parsed = 0
            var rejected = 0
            for offset in 0..<image.dataStart {
                for replacement: UInt8 in [0x00, 0x01, 0x20, 0x80, 0xFF] where replacement != full[offset] {
                    try handle.seek(toOffset: UInt64(offset))
                    try handle.write(contentsOf: Data([replacement]))
                    do {
                        _ = try GGUFFile(path: url.path)
                        parsed += 1
                    } catch is GGUFError {
                        rejected += 1
                    } catch {
                        Issue.record("byte \(offset) set to \(replacement): untyped error \(error)")
                    }
                }
                try handle.seek(toOffset: UInt64(offset))
                try handle.write(contentsOf: Data([full[offset]]))      // restore before the next position
            }
            // Both outcomes must occur, or the sweep proves little: some changes are harmless (a letter of a name,
            // a padding byte), others break a length, a type id or the UTF-8 of a string.
            #expect(parsed > 0 && rejected > 0, "parsed \(parsed), rejected \(rejected)")
        }
    }
}
