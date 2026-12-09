// ByteReader: a cursor over a MappedFile. Every read checks that the bytes exist before it touches them.
//
// Course: P036 (trust boundary). A length read from the file is only a claim; it becomes a number we may
// use after it has been compared with how many bytes really remain.

import Foundation

struct ByteReader {
    let file: MappedFile
    private(set) var offset: Int

    init(file: MappedFile, offset: Int = 0) {
        self.file = file
        self.offset = offset
    }

    var remaining: Int { file.count - offset }

    /// Reads one little-endian integer. `what` names the field for the error message; it is an autoclosure so
    /// that the hot path (parsing 100,000 strings) never builds a message it does not need.
    mutating func read<T: FixedWidthInteger & BitwiseCopyable>(_ type: T.Type, _ what: @autoclosure () -> String) throws -> T {
        let size = MemoryLayout<T>.size
        guard remaining >= size else {
            throw GGUFError.truncated(what: what(), offset: offset, needed: size, available: remaining)
        }
        let value = file.loadLittleEndian(T.self, at: offset)
        offset += size
        return value
    }

    mutating func readFloat32(_ what: @autoclosure () -> String) throws -> Float {
        Float(bitPattern: try read(UInt32.self, what()))
    }

    mutating func readFloat64(_ what: @autoclosure () -> String) throws -> Double {
        Double(bitPattern: try read(UInt64.self, what()))
    }

    /// A GGUF string: a 64-bit byte length, then that many UTF-8 bytes (no terminator).
    /// The length is checked against both the bytes that remain and `maximumLength` before any byte is touched.
    mutating func readString(_ what: @autoclosure () -> String, maximumLength: Int = .max) throws -> String {
        let length = try read(UInt64.self, "length of \(what())")
        let limit = min(UInt64(remaining), UInt64(maximumLength))
        guard length <= limit else {
            throw GGUFError.countTooLarge(what: "length of \(what())", count: length, limit: limit)
        }
        let end = offset + Int(length)           // cannot overflow: length <= remaining
        guard let string = String(validating: file.bytes(offset..<end), as: UTF8.self) else {
            throw GGUFError.invalidUTF8(what: what(), offset: offset)
        }
        offset = end
        return string
    }

}

extension Int {
    /// The smallest multiple of `alignment` that is >= self, with overflow reported instead of trapping.
    func alignedUp(to alignment: Int) -> (value: Int, overflow: Bool) {
        let remainder = self % alignment
        if remainder == 0 { return (self, false) }
        let (sum, overflow) = self.addingReportingOverflow(alignment - remainder)
        return (sum, overflow)
    }
}
