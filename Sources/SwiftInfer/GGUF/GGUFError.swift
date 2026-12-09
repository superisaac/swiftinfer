// Every way a GGUF file can be wrong, as a typed error with a message that says what to do about it.
//
// Course: P036 (parse a model weight format). The lesson's rule is that bytes from a file are untrusted until
// they pass a check, and that one corrupt length or offset must never become an out-of-bounds read.
// So the parser never traps: every failure below is thrown, and the corruption matrix in the tests proves it
// (it also proves that each case here can really be produced).

import Foundation

public enum GGUFError: Error, Equatable, CustomStringConvertible {
    // The file itself
    case cannotOpen(path: String, reason: String)
    case emptyFile(path: String)
    case notGGUF(found: String)
    case bigEndian
    case unsupportedVersion(UInt32)

    // The byte stream
    case truncated(what: String, offset: Int, needed: Int, available: Int)
    case countTooLarge(what: String, count: UInt64, limit: UInt64)
    case invalidUTF8(what: String, offset: Int)

    // Metadata
    case invalidKey(String, reason: String)
    case duplicateKey(String)
    case unknownValueType(UInt32, key: String)
    case invalidBool(UInt8, key: String)
    case nestingTooDeep(key: String)
    case invalidAlignment(String)

    // Tensor directory
    case invalidTensorName(String, reason: String)
    case duplicateTensor(String)
    case invalidDimensionCount(tensor: String, count: UInt32)
    case invalidDimension(tensor: String, index: Int, value: UInt64)
    case unknownTensorType(tensor: String, id: UInt32)
    case rowNotBlockMultiple(tensor: String, columns: Int, type: String, blockSize: Int)
    case sizeOverflow(tensor: String)
    case misalignedTensor(tensor: String, offset: UInt64, alignment: Int)
    case tensorOutOfRange(tensor: String, end: UInt64, fileSize: Int)
    case tensorsOverlap(first: String, second: String)

    public var description: String {
        switch self {
        case .cannotOpen(let path, let reason):
            return "cannot open '\(path)': \(reason)"
        case .emptyFile(let path):
            return "'\(path)' is empty (an interrupted download?)"
        case .notGGUF(let found):
            return "not a GGUF file: it starts with \(found) instead of 47 47 55 46 ('GGUF'). "
                + "An HTML error page or a Git LFS pointer saved under the model's name looks like this; download the file again"
        case .bigEndian:
            return "this looks like a big-endian GGUF file (its version field is byte-swapped); only little-endian files are supported"
        case .unsupportedVersion(let version):
            return "GGUF version \(version) is not supported; this reader reads version 3 (re-export or re-download the model)"
        case .truncated(let what, let offset, let needed, let available):
            return "file ends too early while reading \(what) at byte \(offset): needs \(needed) bytes, only \(available) remain"
        case .countTooLarge(let what, let count, let limit):
            return "\(what) is \(count), more than the \(limit) that can be valid here"
        case .invalidUTF8(let what, let offset):
            return "\(what) at byte \(offset) is not valid UTF-8"
        case .invalidKey(let key, let reason):
            return "invalid metadata key '\(key)': \(reason)"
        case .duplicateKey(let key):
            return "metadata key '\(key)' appears more than once"
        case .unknownValueType(let id, let key):
            return "metadata '\(key)' has unknown value type \(id) (valid types are 0 to 12)"
        case .invalidBool(let byte, let key):
            return "metadata '\(key)' holds a boolean byte of \(byte); only 0 and 1 are valid"
        case .nestingTooDeep(let key):
            return "metadata '\(key)' nests arrays more than \(GGUFFile.maximumArrayDepth) levels deep"
        case .invalidAlignment(let reason):
            return "invalid general.alignment: \(reason)"
        case .invalidTensorName(let name, let reason):
            return "invalid tensor name '\(name)': \(reason)"
        case .duplicateTensor(let name):
            return "tensor '\(name)' appears more than once"
        case .invalidDimensionCount(let tensor, let count):
            return "tensor '\(tensor)' has \(count) dimensions; 1 to \(GGUFFile.maximumDimensions) are supported"
        case .invalidDimension(let tensor, let index, let value):
            return "tensor '\(tensor)' has an impossible size \(value) in dimension \(index)"
        case .unknownTensorType(let tensor, let id):
            return "tensor '\(tensor)' has unknown or removed ggml type id \(id)"
        case .rowNotBlockMultiple(let tensor, let columns, let type, let blockSize):
            return "tensor '\(tensor)' has \(columns) columns, which is not a multiple of the \(type) block size \(blockSize)"
        case .sizeOverflow(let tensor):
            return "tensor '\(tensor)' is so large that its byte count overflows"
        case .misalignedTensor(let tensor, let offset, let alignment):
            return "tensor '\(tensor)' starts at data offset \(offset), which is not a multiple of the alignment \(alignment)"
        case .tensorOutOfRange(let tensor, let end, let fileSize):
            return "tensor '\(tensor)' would end at byte \(end), past the end of the \(fileSize)-byte file (truncated download?)"
        case .tensorsOverlap(let first, let second):
            return "tensors '\(first)' and '\(second)' overlap in the file"
        }
    }
}
