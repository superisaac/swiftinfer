// MappedFile: a read-only memory map of a whole file.
//
// Course: P036 and P002. Together with BufferViews.swift this is one of the only two places in the project with
// unsafe pointers. Everything else reads the file through the small, bounds-checked API below.
//
// Why mmap: the model file is 144 MB to 7 GB. Mapping it costs no copy and no wait; the OS pages bytes in as
// they are touched, and later (M5) the same pages are handed to the GPU without copying (plan decision D2).
//
// The one thing mmap cannot defend against: if another process truncates the file while it is mapped, touching a
// page beyond the new end raises SIGBUS. Model files are treated as immutable inputs; the file size is read once
// and every later bounds check uses that size.

import Foundation

public final class MappedFile: @unchecked Sendable {
    // @unchecked Sendable: the mapping is PROT_READ and never changes after init, so any thread may read it.
    public let path: String
    /// File size in bytes.
    public let count: Int
    private let base: UnsafeRawPointer

    public init(path: String) throws {
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else {
            throw GGUFError.cannotOpen(path: path, reason: String(cString: strerror(errno)))
        }
        defer { close(descriptor) }          // the mapping stays valid after the descriptor is closed

        var info = stat()
        guard fstat(descriptor, &info) == 0 else {
            throw GGUFError.cannotOpen(path: path, reason: String(cString: strerror(errno)))
        }
        guard (info.st_mode & S_IFMT) == S_IFREG else {
            throw GGUFError.cannotOpen(path: path, reason: "not a regular file")
        }
        guard info.st_size > 0 else { throw GGUFError.emptyFile(path: path) }
        guard let size = Int(exactly: info.st_size) else {
            throw GGUFError.cannotOpen(path: path, reason: "file is too large to map")
        }
        guard let address = mmap(nil, size, PROT_READ, MAP_PRIVATE, descriptor, 0), address != MAP_FAILED else {
            throw GGUFError.cannotOpen(path: path, reason: "mmap failed: \(String(cString: strerror(errno)))")
        }
        self.path = path
        self.count = size
        self.base = UnsafeRawPointer(address)
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: base), count)
    }

    /// Address of the first byte. Valid for `count` bytes while this object is alive. M5 binds it to a GPU buffer.
    public var baseAddress: UnsafeRawPointer { base }

    /// Reads a little-endian integer at `offset`. The caller (ByteReader) has already checked the bounds; the
    /// precondition only guards against a programming mistake, never against bad file contents.
    func loadLittleEndian<T: FixedWidthInteger & BitwiseCopyable>(_ type: T.Type, at offset: Int) -> T {
        precondition(offset >= 0 && offset <= count - MemoryLayout<T>.size, "read outside the mapped file")
        // loadUnaligned: GGUF fields are packed with no alignment, so a plain typed load could trap.
        return T(littleEndian: base.loadUnaligned(fromByteOffset: offset, as: T.self))
    }

    /// The bytes in `range`. Same contract as `loadLittleEndian`.
    func bytes(_ range: Range<Int>) -> UnsafeRawBufferPointer {
        precondition(range.lowerBound >= 0 && range.upperBound <= count, "range outside the mapped file")
        return UnsafeRawBufferPointer(start: base + range.lowerBound, count: range.count)
    }
}
