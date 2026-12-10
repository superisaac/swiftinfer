// The matrix-vector product of the CPU model: one weight matrix of the file times one activation vector.
//
// Course: P004 (GEMV), P032 and P033 (decode while multiplying), P002 (row addressing). Plan sections 7.2, 7.5 and D-8.
//
// `y[r] = dot(row r of W, x)` for every row of `W` in the layout of plan C1 (`[columns, rows]`, the first dimension
// contiguous). The weights are read from the memory-mapped file in their stored format, one row at a time, and decoded while
// they are accumulated (`GGMLType.dot`, which sums in Double): nothing is converted ahead of time.
//
// Threads (decision D-8, the only place the CPU model uses them). The rows are independent, so they are cut into one
// contiguous block per worker and run through `DispatchQueue.concurrentPerform`. Each row's dot product is computed by a
// single thread in a fixed order, so the result is the same for any number of workers, bit for bit. A test checks that.
//
// One unsafe thing happens here: the workers write into the same output buffer through an `UnsafeMutableBufferPointer`.
// That is sound because the blocks are disjoint, so no element is written by two workers and none is read while it is written.

import Foundation

/// The three buffers every worker uses: the matrix bytes and the vector, which are only read, and the output, which each worker
/// writes in its own block of rows. `@unchecked Sendable` is the promise that this is all they do (see the header).
private struct SharedBuffers: @unchecked Sendable {
    let matrix: UnsafeRawBufferPointer
    let vector: UnsafeBufferPointer<Float>
    let output: UnsafeMutableBufferPointer<Float>
}

/// Collects the first error thrown by any worker. `concurrentPerform` cannot throw, so a worker records its error here and the
/// caller rethrows it afterwards. The lock protects the one stored property.
private final class FirstFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: (any Error)?

    func record(_ error: any Error) {
        lock.lock()
        defer { lock.unlock() }
        if stored == nil { stored = error }
    }

    var error: (any Error)? {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }
}

/// `weight · x`, with the matrix read straight from `file`.
///
/// - Parameter workers: how many threads share the rows. nil: one per processor, or fewer when there are few rows.
///   The result does not depend on it.
func cpuGEMV(_ weight: TensorInfo, in file: GGUFFile, x: [Float], workers requested: Int? = nil) throws -> [Float] {
    guard x.count == weight.columns else {
        throw FormatError.lengthMismatch(what: "the vector", expected: weight.columns, actual: x.count)
    }
    guard weight.type.hasCPUDecoder else { throw FormatError.unsupported(weight.type) }

    let rows = weight.rows
    let rowBytes = weight.rowByteCount
    let columns = weight.columns
    let type = weight.type
    let workers = max(1, min(requested ?? ProcessInfo.processInfo.activeProcessorCount, rows))
    let blockSize = (rows + workers - 1) / workers

    var result = [Float](repeating: 0, count: rows)
    let failure = FirstFailure()
    file.withBytes(of: weight) { bytes in
        x.withUnsafeBufferPointer { vector in
            result.withUnsafeMutableBufferPointer { output in
                let shared = SharedBuffers(matrix: bytes, vector: vector, output: output)
                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                    let lower = worker * blockSize
                    let upper = min(rows, lower + blockSize)
                    guard lower < upper else { return }
                    do {
                        for row in lower..<upper {
                            let bytesOfRow = UnsafeRawBufferPointer(rebasing: shared.matrix[row * rowBytes ..< (row + 1) * rowBytes])
                            shared.output[row] = try type.dot(row: bytesOfRow, columns: columns, with: shared.vector)
                        }
                    } catch {
                        failure.record(error)
                    }
                }
            }
        }
    }
    if let error = failure.error { throw error }
    return result
}
