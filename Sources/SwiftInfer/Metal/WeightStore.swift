// WeightStore: the model file, handed to the GPU without a copy (plan decision D2; course P036 and P002).
//
// `MappedFile` already maps the whole file into memory for the CPU. On Apple silicon the GPU reads the same memory, so one
// `MTLBuffer` wrapped around those pages (`makeBuffer(bytesNoCopy:)`) lets a kernel read every quantized block exactly as the
// file stores it. Loading costs nothing, the memory in use equals the file size, and no weight is ever converted.
//
// `bytesNoCopy` has two requirements. The address must be page-aligned, which an mmap result always is. The length must be a
// multiple of the 16 KiB page, so the file size is rounded up: the tail of the last page reads as zeros and no tensor lies in it.
// The buffer is created untracked: it is never written, so Metal has no hazards to track between dispatches that read it.
//
// A tensor is addressed as a buffer and a byte offset, `TensorInfo.offset`, which is absolute in the file and can be above
// 4 GiB (verified on this machine, plan 4.1, and by a test with a sparse file). Kernels receive the buffer already offset to the
// tensor's first byte and compute `row * rowBytes` in 64 bits (plan risk R7).
//
// The mapping belongs to the `GGUFFile`; this class keeps the file alive for as long as the buffer exists.

import Foundation
import Metal

/// A weight matrix, or a vector, as a kernel sees it: where its first byte is, what format it is in, and its shape.
public struct WeightBinding {
    public let buffer: MTLBuffer
    /// Byte offset of the first element inside `buffer`.
    public let offset: Int
    public let type: GGMLType
    public let rows: Int
    /// The contiguous dimension: the length of one row, and of the vector a matrix product consumes.
    public let columns: Int

    public init(buffer: MTLBuffer, offset: Int, type: GGMLType, rows: Int, columns: Int) {
        self.buffer = buffer
        self.offset = offset
        self.type = type
        self.rows = rows
        self.columns = columns
    }
}

public final class WeightStore {
    public let file: GGUFFile
    public let buffer: MTLBuffer
    /// What was mapped: the file size rounded up to whole pages.
    public var mappedBytes: Int { buffer.length }

    public init(file: GGUFFile, context: MetalContext) throws {
        let page = Int(getpagesize())
        let length = (file.file.count + page - 1) / page * page
        // One buffer for the whole file. A file longer than the device allows would have to be split on tensor boundaries,
        // which only a model far bigger than the ones this project targets would need.
        guard length <= context.device.maxBufferLength else { throw MetalError.allocationFailed(bytes: length) }
        // Invariant: the pages are read-only and never change while the file object lives, and the GPU only reads them.
        let base = UnsafeMutableRawPointer(mutating: file.file.baseAddress)
        guard let buffer = context.device.makeBuffer(
            bytesNoCopy: base, length: length, options: [.storageModeShared, .hazardTrackingModeUntracked], deallocator: nil)
        else { throw MetalError.allocationFailed(bytes: length) }
        self.file = file
        self.buffer = buffer
    }

    /// The tensor as a kernel argument. The directory was validated when the file was opened, so the range is inside the buffer.
    public func binding(_ tensor: TensorInfo) -> WeightBinding {
        precondition(tensor.end <= buffer.length, "tensor \(tensor.name) lies outside the mapped file")
        return WeightBinding(buffer: buffer, offset: tensor.offset, type: tensor.type, rows: tensor.rows, columns: tensor.columns)
    }

    /// A tensor of the file by name, as a kernel argument.
    public func binding(named name: String) throws -> WeightBinding {
        guard let tensor = file.tensor(named: name) else { throw MetalError.invalidArgument("the file has no tensor named \(name)") }
        return binding(tensor)
    }
}
