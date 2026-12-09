// GGUFFile: the header of a GGUF model file (typed metadata and the tensor directory) over a memory-mapped file.
//
// Course: P036 (trust order) and P002 (bytes, offsets, alignment). Every number read from the file is a claim.
// It is used only after the check that guards it, and the checks run in this order:
//
//   1. magic, then version                 is this a file we can read at all?
//   2. entry counts                        can the bytes that remain even hold that many entries?
//   3. metadata keys, types and values     each length is compared with the bytes that remain, then bytes are read
//   4. tensor names, dims, types, sizes    a size is a product of untrusted numbers, so it is multiplied with overflow checks
//   5. alignment, then the data start      the data section begins at the next multiple of the alignment
//   6. tensor ranges                       inside the file, aligned, and not overlapping each other
//
// Only after step 6 does a tensor get an absolute offset that other code may use. Nothing here traps on bad input:
// every failure is a thrown GGUFError, and the corruption matrix in the tests checks that.
//
// File layout (GGUF version 3, all integers little-endian, fields packed with no alignment between them):
//
//   "GGUF" | version u32 | tensor_count u64 | metadata_count u64
//   metadata_count × ( key: string | value type u32 | value )
//   tensor_count   × ( name: string | n_dims u32 | dims u64 × n_dims | ggml type u32 | offset u64 )
//   zero padding up to the next multiple of the alignment     <- the data section starts here
//   tensor data; every tensor starts at a multiple of the alignment, its offset counted from the data section start
//
//   string = length u64, then that many UTF-8 bytes, no terminator

import Foundation

public final class GGUFFile: Sendable {
    // Limits and defaults. The first four come from the format; the last two are this reader's own guards.
    public static let supportedVersion: UInt32 = 3
    public static let defaultAlignment = 32
    public static let maximumKeyLength = 65_535
    public static let maximumTensorNameLength = 64
    /// The most dimensions ggml supports (GGML_MAX_DIMS).
    public static let maximumDimensions = 4
    /// How deeply arrays may nest. Real files use one level. The bound keeps a hostile file from exhausting the stack.
    public static let maximumArrayDepth = 4
    /// The most elements one metadata array may claim. Every element becomes a 24-byte Swift value, so without a cap
    /// a small crafted file could ask for far more memory than it is long. Real vocabularies are below 1,000,000.
    public static let maximumArrayCount = 1 << 24

    /// The fewest bytes one metadata entry takes: key length (8) + value type (4) + a one-byte value.
    private static let minimumMetadataEntryBytes = 13
    /// The fewest bytes one tensor-directory entry takes: name length (8) + dimension count (4) + type (4) + offset (8).
    private static let minimumTensorEntryBytes = 24

    /// The mapping. Anything that holds a pointer into the file (a GPU buffer, from M5 on) must keep this alive.
    public let file: MappedFile
    public let version: UInt32
    /// From `general.alignment`, or 32 when the file does not say.
    public let alignment: Int
    /// Metadata keys in file order, so a listing looks the way the converter wrote it.
    public let metadataKeys: [String]
    public let metadata: [String: GGUFValue]
    /// Tensors in file order.
    public let tensors: [TensorInfo]
    /// One past the last byte of the tensor directory (before the padding).
    public let tensorDirectoryEnd: Int
    /// Where the data section begins: `tensorDirectoryEnd` rounded up to the alignment.
    public let dataStart: Int
    private let tensorIndex: [String: Int]

    public convenience init(path: String) throws {
        try self.init(file: MappedFile(path: path))
    }

    public init(file: MappedFile) throws {
        var reader = ByteReader(file: file)

        // 1. Magic and version.
        let magic = try reader.read(UInt32.self, "the magic number")
        guard magic == 0x4655_4747 else {                    // the bytes "GGUF" read as a little-endian integer
            throw GGUFError.notGGUF(found: GGUFFile.describe(magic: magic))
        }
        let version = try reader.read(UInt32.self, "the version")
        guard version == GGUFFile.supportedVersion else {
            // The format cannot say which byte order a file uses. A big-endian version 3 reads here as 0x03000000.
            if (1...3).contains(version.byteSwapped) { throw GGUFError.bigEndian }
            throw GGUFError.unsupportedVersion(version)
        }

        // 2. Counts. Each entry takes some minimum number of bytes, so a count the rest of the file cannot hold is false.
        let tensorCount = try reader.read(UInt64.self, "the tensor count")
        let metadataCount = try reader.read(UInt64.self, "the metadata entry count")
        try GGUFFile.checkCount(tensorCount, what: "tensor count", minimumEntryBytes: GGUFFile.minimumTensorEntryBytes, reader: reader)
        try GGUFFile.checkCount(metadataCount, what: "metadata entry count", minimumEntryBytes: GGUFFile.minimumMetadataEntryBytes, reader: reader)

        // 3. Metadata, then 4. the tensor directory.
        let (keys, metadata) = try GGUFFile.readMetadata(&reader, count: Int(metadataCount))
        let declared = try GGUFFile.readTensorEntries(&reader, count: Int(tensorCount))
        let directoryEnd = reader.offset

        // 5. Alignment and the data start.
        var alignment = GGUFFile.defaultAlignment
        if let stored = metadata["general.alignment"] {
            guard case .uint32(let value) = stored else {
                throw GGUFError.invalidAlignment("it must be a uint32, but it is stored as \(stored.type)")
            }
            guard value != 0, value % 8 == 0 else {
                throw GGUFError.invalidAlignment("\(value) is not a nonzero multiple of 8")
            }
            alignment = Int(value)
        }
        let (start, overflow) = directoryEnd.alignedUp(to: alignment)
        guard !overflow, start <= file.count else {
            throw GGUFError.truncated(
                what: "the padding before the tensor data", offset: directoryEnd,
                needed: overflow ? alignment : start - directoryEnd, available: file.count - directoryEnd)
        }

        // 6. Ranges.
        let tensors = try GGUFFile.placeTensors(declared, dataStart: start, alignment: alignment, fileSize: file.count)

        self.file = file
        self.version = version
        self.alignment = alignment
        self.metadataKeys = keys
        self.metadata = metadata
        self.tensors = tensors
        self.tensorDirectoryEnd = directoryEnd
        self.dataStart = start
        self.tensorIndex = Dictionary(uniqueKeysWithValues: tensors.enumerated().map { ($1.name, $0) })
    }

    // MARK: Using a parsed file

    public var path: String { file.path }

    public subscript(key: String) -> GGUFValue? { metadata[key] }

    public func tensor(named name: String) -> TensorInfo? {
        tensorIndex[name].map { tensors[$0] }
    }

    /// One past the last byte any tensor uses. Equals `dataStart` when there are no tensors.
    public var dataEnd: Int { tensors.map(\.end).max() ?? dataStart }

    /// Bytes after the last tensor. Converters write none, so this is 0 for all three pinned model files (plan 4.2).
    public var trailingByteCount: Int { file.count - dataEnd }

    /// Runs `body` on the tensor's bytes. The pointer is valid only inside `body`; the file stays mapped meanwhile.
    public func withBytes<Result>(
        of tensor: TensorInfo, _ body: (UnsafeRawBufferPointer) throws -> Result
    ) rethrows -> Result {
        try withExtendedLifetime(file) { try body(file.bytes(tensor.offset..<tensor.end)) }
    }

    // MARK: Parsing steps

    private static func checkCount(_ count: UInt64, what: String, minimumEntryBytes: Int, reader: ByteReader) throws {
        let limit = UInt64(reader.remaining / minimumEntryBytes)
        guard count <= limit else { throw GGUFError.countTooLarge(what: what, count: count, limit: limit) }
    }

    /// "47 47 4D 4C ('GGML')": the four bytes in file order, with their text when it is printable.
    private static func describe(magic: UInt32) -> String {
        let bytes = (0..<4).map { UInt8(truncatingIfNeeded: magic >> (8 * UInt32($0))) }
        let hex = bytes.map { String(format: "%02X", $0) }.joined(separator: " ")
        let printable = bytes.allSatisfy { $0 >= 0x20 && $0 < 0x7F }
        return printable ? "\(hex) ('\(String(decoding: bytes, as: UTF8.self))')" : hex
    }

    private static func readMetadata(_ reader: inout ByteReader, count: Int) throws -> (keys: [String], values: [String: GGUFValue]) {
        var keys: [String] = []
        var values: [String: GGUFValue] = [:]
        // No reserveCapacity(count): the count is only a claim that passed a sanity bound, and the real entries
        // below decide how much memory is used.
        for index in 0..<count {
            // The spec asks for ASCII keys. Any valid UTF-8 is accepted because nothing downstream depends on it.
            let key = try reader.readString("metadata key \(index)", maximumLength: maximumKeyLength)
            guard !key.isEmpty else { throw GGUFError.invalidKey(key, reason: "it is empty") }
            let typeID = try reader.read(UInt32.self, "the value type of '\(key)'")
            guard let type = GGUFValueType(rawValue: typeID) else { throw GGUFError.unknownValueType(typeID, key: key) }
            let value = try readValue(of: type, key: key, enclosingArrays: 0, from: &reader)
            guard values.updateValue(value, forKey: key) == nil else { throw GGUFError.duplicateKey(key) }
            keys.append(key)
        }
        return (keys, values)
    }

    private static func readValue(
        of type: GGUFValueType, key: String, enclosingArrays: Int, from reader: inout ByteReader
    ) throws -> GGUFValue {
        switch type {
        case .uint8: return .uint8(try reader.read(UInt8.self, "a value of '\(key)'"))
        case .int8: return .int8(try reader.read(Int8.self, "a value of '\(key)'"))
        case .uint16: return .uint16(try reader.read(UInt16.self, "a value of '\(key)'"))
        case .int16: return .int16(try reader.read(Int16.self, "a value of '\(key)'"))
        case .uint32: return .uint32(try reader.read(UInt32.self, "a value of '\(key)'"))
        case .int32: return .int32(try reader.read(Int32.self, "a value of '\(key)'"))
        case .uint64: return .uint64(try reader.read(UInt64.self, "a value of '\(key)'"))
        case .int64: return .int64(try reader.read(Int64.self, "a value of '\(key)'"))
        case .float32: return .float32(try reader.readFloat32("a value of '\(key)'"))
        case .float64: return .float64(try reader.readFloat64("a value of '\(key)'"))
        case .bool:
            // The spec leaves other bytes undefined, so they are refused instead of read as "true".
            let byte = try reader.read(UInt8.self, "a value of '\(key)'")
            guard byte <= 1 else { throw GGUFError.invalidBool(byte, key: key) }
            return .bool(byte == 1)
        case .string:
            return .string(try reader.readString("a string value of '\(key)'"))
        case .array:
            let depth = enclosingArrays + 1
            guard depth <= maximumArrayDepth else { throw GGUFError.nestingTooDeep(key: key) }
            let elementID = try reader.read(UInt32.self, "the element type of array '\(key)'")
            guard let element = GGUFValueType(rawValue: elementID) else {
                throw GGUFError.unknownValueType(elementID, key: key)
            }
            let count = try reader.read(UInt64.self, "the element count of array '\(key)'")
            let limit = min(UInt64(reader.remaining / element.minimumByteCount), UInt64(maximumArrayCount))
            guard count <= limit else {
                throw GGUFError.countTooLarge(what: "the element count of array '\(key)'", count: count, limit: limit)
            }
            var values: [GGUFValue] = []
            values.reserveCapacity(Int(count))        // safe: count passed the bound above
            for _ in 0..<Int(count) {
                values.append(try readValue(of: element, key: key, enclosingArrays: depth, from: &reader))
            }
            return .array(element: element, values: values)
        }
    }

    /// A tensor directory entry as stored, with sizes computed but the position not yet validated.
    private struct DeclaredTensor {
        let name: String
        let dims: [Int]
        let type: GGMLType
        let elementCount: Int
        let byteCount: Int
        /// As stored: counted from the start of the data section.
        let dataOffset: UInt64
    }

    private static func readTensorEntries(_ reader: inout ByteReader, count: Int) throws -> [DeclaredTensor] {
        var declared: [DeclaredTensor] = []
        var seen = Set<String>()
        for index in 0..<count {
            let name = try reader.readString("tensor name \(index)", maximumLength: maximumTensorNameLength)
            guard !name.isEmpty else { throw GGUFError.invalidTensorName(name, reason: "it is empty") }

            let dimensionCount = try reader.read(UInt32.self, "the dimension count of tensor '\(name)'")
            guard dimensionCount >= 1, dimensionCount <= UInt32(maximumDimensions) else {
                throw GGUFError.invalidDimensionCount(tensor: name, count: dimensionCount)
            }
            var dims: [Int] = []
            for axis in 0..<Int(dimensionCount) {
                let size = try reader.read(UInt64.self, "dimension \(axis) of tensor '\(name)'")
                guard size >= 1, let fitted = Int(exactly: size) else {
                    throw GGUFError.invalidDimension(tensor: name, index: axis, value: size)
                }
                dims.append(fitted)
            }
            let typeID = try reader.read(UInt32.self, "the type of tensor '\(name)'")
            guard let type = GGMLType(rawValue: typeID) else { throw GGUFError.unknownTensorType(tensor: name, id: typeID) }
            let dataOffset = try reader.read(UInt64.self, "the offset of tensor '\(name)'")

            // The size is a product of numbers from the file, so every multiplication reports overflow.
            guard dims[0] % type.blockSize == 0 else {
                throw GGUFError.rowNotBlockMultiple(tensor: name, columns: dims[0], type: type.name, blockSize: type.blockSize)
            }
            var elementCount = 1
            for size in dims {
                let (product, overflow) = elementCount.multipliedReportingOverflow(by: size)
                guard !overflow else { throw GGUFError.sizeOverflow(tensor: name) }
                elementCount = product
            }
            let (byteCount, overflow) = (elementCount / type.blockSize).multipliedReportingOverflow(by: type.bytesPerBlock)
            guard !overflow else { throw GGUFError.sizeOverflow(tensor: name) }

            guard seen.insert(name).inserted else { throw GGUFError.duplicateTensor(name) }
            declared.append(DeclaredTensor(
                name: name, dims: dims, type: type, elementCount: elementCount, byteCount: byteCount, dataOffset: dataOffset))
        }
        return declared
    }

    /// Turns stored offsets into absolute ones, proving on the way that each range is aligned and inside the file,
    /// and afterwards that no two ranges overlap.
    private static func placeTensors(
        _ declared: [DeclaredTensor], dataStart: Int, alignment: Int, fileSize: Int
    ) throws -> [TensorInfo] {
        var tensors: [TensorInfo] = []
        for entry in declared {
            guard entry.dataOffset % UInt64(alignment) == 0 else {
                throw GGUFError.misalignedTensor(tensor: entry.name, offset: entry.dataOffset, alignment: alignment)
            }
            // All three numbers are unsigned 64-bit here, so the sums cannot go negative; overflow is still reported.
            let (start, startOverflow) = UInt64(dataStart).addingReportingOverflow(entry.dataOffset)
            let (end, endOverflow) = start.addingReportingOverflow(UInt64(entry.byteCount))
            guard !startOverflow, !endOverflow, end <= UInt64(fileSize) else {
                throw GGUFError.tensorOutOfRange(
                    tensor: entry.name, end: startOverflow || endOverflow ? .max : end, fileSize: fileSize)
            }
            tensors.append(TensorInfo(
                name: entry.name, dims: entry.dims, type: entry.type, offset: Int(start),
                byteCount: entry.byteCount, elementCount: entry.elementCount))
        }

        // Sorted by position, any overlap shows up between neighbours.
        let byPosition = tensors.indices.sorted { tensors[$0].offset < tensors[$1].offset }
        for (earlier, later) in zip(byPosition, byPosition.dropFirst()) where tensors[earlier].end > tensors[later].offset {
            throw GGUFError.tensorsOverlap(first: tensors[earlier].name, second: tensors[later].name)
        }
        return tensors
    }
}
