// The GEMV roofline: one large matrix-vector product, measured against the memory bandwidth (course P006 and P044; plan M9a).
//
// A decode step is a sequence of GEMVs, so the product is where a bandwidth-bound engine spends its time. This command isolates
// it: a matrix of the given shape, one vector, many products encoded into one command buffer, and the GPU's own clock. The bytes
// per product are the matrix plus the vector (the output is a few kilobytes and is not counted); the comparison is the streaming
// read probe of `metal-info`, not a synthetic peak.
//
// Bytes are MODELED from the shape and format, the time is MEASURED by the GPU, and both labels are printed.

import Foundation
import Metal

public struct RooflineOptions: Sendable {
    public var rows = 49_152
    public var columns = 576
    public var format = GGMLType.q8_0
    public var repetitions = 20

    public init() {}
}

public enum RooflineError: Error, Equatable, CustomStringConvertible {
    case unsupportedFormat(GGMLType)
    case badShape

    public var description: String {
        switch self {
        case .unsupportedFormat(let type):
            return "roofline: no GEMV kernel for \(type.name)"
        case .badShape:
            return "roofline: rows and columns must be positive, and columns a whole number of blocks"
        }
    }
}

public func runRoofline(options: RooflineOptions) throws -> String {
    guard options.rows > 0, options.columns > 0, options.repetitions > 0,
          let rowBytes = options.format.rowByteCount(columns: options.columns) else {
        throw RooflineError.badShape
    }
    guard options.format.hasGPUKernel else { throw RooflineError.unsupportedFormat(options.format) }
    let context = try MetalContext()
    let matrixBytes = options.rows * rowBytes
    let matrix = try context.makeBuffer(length: matrixBytes)
    // A repeating pattern is enough: the measurement reads every byte once and does not depend on the values.
    let pattern = [UInt8](repeating: 0x3C, count: 4096)
    var offset = 0
    while offset < matrixBytes {
        matrix.write(Array(pattern.prefix(min(pattern.count, matrixBytes - offset))), atByte: offset)
        offset += pattern.count
    }
    let x = try context.makeBuffer(length: options.columns * MemoryLayout<Float>.stride)
    x.write([Float](repeating: 0.5, count: options.columns))
    let y = try context.makeBuffer(length: options.rows * MemoryLayout<Float>.stride)
    let binding = WeightBinding(buffer: matrix, offset: 0, type: options.format, rows: options.rows, columns: options.columns)
    let step = try StepEncoder(context: context)
    for _ in 0..<options.repetitions { try step.gemv(binding, x: x, into: y) }
    try step.finish()
    let seconds = step.gpuSeconds
    let bytesPerProduct = matrixBytes + options.columns * MemoryLayout<Float>.stride
    let achieved = seconds > 0 ? Double(bytesPerProduct * options.repetitions) / seconds / 1e9 : 0
    let probe = try context.measureBandwidth(bytes: 512 << 20, runs: 5)
    let share = probe.bestGBps > 0 ? achieved / probe.bestGBps * 100 : 0

    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 14, withPad: " ", startingAt: 0) + value) }
    row("device", context.device.name)
    row("shape", "\(groupedDigits(options.rows)) rows x \(options.columns) columns, \(options.format.name), \(options.repetitions) products")
    row("bytes", "[modeled] \(formatByteCount(bytesPerProduct)) per product (matrix \(formatByteCount(matrixBytes)) + vector)")
    row("time", String(format: "[measured] %.3f ms per product (GPU's own clock, one command buffer)", seconds / Double(options.repetitions) * 1000))
    row("achieved", String(format: "[modeled bytes / measured time] %.0f GB/s", achieved))
    row("probe", String(format: "[measured] streaming read: best %.0f GB/s, mean %.0f GB/s", probe.bestGBps, probe.meanGBps))
    row("share", String(format: "[modeled / measured] %.0f%% of the probe's best", share))
    row("target", "70% of the probe on a large matrix is the M9a goal; the guide records the prediction before each change")
    return lines.joined(separator: "\n") + "\n"
}
