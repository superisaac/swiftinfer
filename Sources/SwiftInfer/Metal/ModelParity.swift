// ModelParity: the Metal model against the CPU model, capture by capture (course P042; plan verification layer 5).
//
// Both models run the same tokens from an empty cache, step by step. At every position each one hands its named intermediates to a
// `CaptureLog`, and the two logs are compared in order. A disagreement is reported at the first capture that is out of tolerance,
// which names the first kernel whose output is wrong; everything computed before it agreed, so the fault is in that kernel or in
// the one step between it and the capture before it.
//
// The Metal model is run in capture mode here, which commits one command buffer per capture. That is slow and is the point: it is
// a diagnostic. The speed of the real path is measured by `bench`, and a test shows that the logits are the same either way.

import Foundation

public struct ModelParityReport: Sendable {
    public let tokens: [Int]
    /// One report per position, in order.
    public let positions: [CaptureReport]

    public var isWithinTolerance: Bool { positions.allSatisfy(\.isWithinTolerance) }

    /// The first capture, in the order of computation (positions first, then the order inside a step), that is out of tolerance.
    public var firstDivergence: (position: Int, difference: CaptureDifference)? {
        for (position, report) in positions.enumerated() {
            if let difference = report.firstDivergence { return (position, difference) }
        }
        return nil
    }

    /// The capture that came closest to its limit, over all positions (above 1 means it is over).
    public var worst: (position: Int, difference: CaptureDifference)? {
        var best: (position: Int, difference: CaptureDifference)?
        for (position, report) in positions.enumerated() {
            guard let difference = report.worst else { continue }
            if best == nil || difference.worstRatio > best!.difference.worstRatio { best = (position, difference) }
        }
        return best
    }

    public var captureCount: Int { positions.reduce(0) { $0 + $1.differences.count } }

    /// One sentence: the first divergence, or how close to the limit the closest capture came.
    public var summary: String {
        if let first = firstDivergence {
            return "position \(first.position), \(positions[first.position].summary)"
        }
        guard let worst else { return "nothing was compared" }
        return "all \(captureCount) captures of \(positions.count) positions are within tolerance; the closest is \(worst.difference.name) "
            + "at position \(worst.position), \(String(format: "%.3f", worst.difference.worstRatio)) of the allowance "
            + "(largest absolute error \(String(format: "%.3g", worst.difference.maxAbsoluteError)))"
    }
}

/// The tolerance for whole-model captures. A model is 30 layers of Float32 sums against Double ones, and rounding grows with
/// depth; it is calibrated by measurement (guide chapter 5), not by what makes a test pass.
public let modelParityTolerance = CaptureTolerance(absolute: 1e-4, relative: 2e-4, vectorRelative: 2e-5)

/// Runs `tokens` through a CPU model and a Metal model built from the same weights, and compares every capture.
///
/// - Parameter context: a GPU context to use. nil: the Metal model makes its own.
public func compareMetalWithCPU(
    weights: ModelWeights, tokens: [Int], tolerance: CaptureTolerance = modelParityTolerance, context: MetalContext? = nil
) throws -> ModelParityReport {
    var cpu = try CPUModel(weights: weights, capacity: max(tokens.count, 1))
    let gpu = try MetalModel(weights: weights, capacity: max(tokens.count, 1), context: context)
    var reports: [CaptureReport] = []
    for (position, token) in tokens.enumerated() {
        let expected = CaptureLog()
        let actual = CaptureLog()
        _ = try cpu.step(token: token, position: position, capture: expected.record)
        _ = try gpu.step(token: token, position: position, capture: actual.record)
        reports.append(try compareCaptures(reference: expected.captures, candidate: actual.captures, tolerance: tolerance))
    }
    return ModelParityReport(tokens: tokens, positions: reports)
}
