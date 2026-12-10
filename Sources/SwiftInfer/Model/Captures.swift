// Captures: the named intermediates of one decode step, and the comparison that finds where two backends first disagree.
//
// Course: P042 (find the first divergence). Plan sections 7.5, 7.8 and verification layer 5.
//
// When the Metal model gives other logits than the CPU model, "the logits differ" says nothing about which kernel is wrong, and the
// two models are 30 layers and about 400 dispatches deep. So both can be run in a mode where every named intermediate is handed
// to a closure, in the order it is computed, and the two lists are compared from the front. The first entry that is not within
// tolerance names the first kernel whose output is wrong: everything before it agreed, and everything after it is infected.
//
// The names follow llama.cpp's own callback names where it has one (`inp_embd`, `attn_norm`, `Qcur`, `Kcur`, `Vcur`, `ffn_inp`,
// `ffn_norm`, `l_out`, `result_norm`, `result_output`), each with the layer after a dash, so that a dump of llama.cpp's
// `eval-callback` can be read next to ours. Two names are this engine's own: `attn_context` (the attention output, before the
// output projection) and `ffn_act` (silu(gate) * up, before the down projection). Q and K are captured after RoPE, V as projected.
//
// This file is the single place that spells the names, so that the CPU model, the Metal model and the tests cannot drift apart.

import Foundation

/// A closure that sees one named intermediate. The values are a copy: the closure may keep them.
public typealias CaptureHandler = (String, [Float]) -> Void

public enum CaptureName {
    public static let embedding = "inp_embd"
    public static func attentionNorm(_ layer: Int) -> String { "attn_norm-\(layer)" }
    public static func query(_ layer: Int) -> String { "Qcur-\(layer)" }
    public static func key(_ layer: Int) -> String { "Kcur-\(layer)" }
    public static func value(_ layer: Int) -> String { "Vcur-\(layer)" }
    public static func attentionContext(_ layer: Int) -> String { "attn_context-\(layer)" }
    public static func attentionResidual(_ layer: Int) -> String { "ffn_inp-\(layer)" }
    public static func feedForwardNorm(_ layer: Int) -> String { "ffn_norm-\(layer)" }
    public static func feedForwardActivation(_ layer: Int) -> String { "ffn_act-\(layer)" }
    public static func moeTopK(_ layer: Int) -> String { "ffn_moe_topk-\(layer)" }
    public static func moeWeights(_ layer: Int) -> String { "ffn_moe_weights-\(layer)" }
    public static func moeOutput(_ layer: Int) -> String { "ffn_moe_out-\(layer)" }
    public static func layerOutput(_ layer: Int) -> String { "l_out-\(layer)" }
    public static let finalNorm = "result_norm"
    public static let logits = "result_output"

    /// Every name a decoder of `layerCount` blocks produces for one token, in order: 9 per dense layer and 3 around them, or
    /// 10 per mixture-of-experts layer (plan 7.5 and 7.7).
    public static func sequence(layerCount: Int, mixtureOfExperts: Bool = false) -> [String] {
        var names = [embedding]
        for layer in 0..<layerCount {
            names += [attentionNorm(layer), query(layer), key(layer), value(layer), attentionContext(layer), attentionResidual(layer),
                      feedForwardNorm(layer)]
            if mixtureOfExperts {
                names += [moeTopK(layer), moeWeights(layer), moeOutput(layer)]
            } else {
                names += [feedForwardActivation(layer)]
            }
            names.append(layerOutput(layer))
        }
        names += [finalNorm, logits]
        return names
    }
}

public struct Capture: Sendable {
    public let name: String
    public let values: [Float]
}

/// Collects what a step hands to its capture closure.
public final class CaptureLog {
    public private(set) var captures: [Capture] = []

    public init() {}

    public func record(_ name: String, _ values: [Float]) {
        captures.append(Capture(name: name, values: values))
    }
}

/// How far a candidate element may be from the reference: `absolute + relative * |reference| + vectorRelative * (largest |reference|
/// of the vector)`. The last term is for deep intermediates: rounding errors scale with the largest numbers that went into a
/// result, not with the result's own size, so a small element next to a large one is allowed the error of the large one.
public struct CaptureTolerance: Equatable, Sendable {
    public var absolute: Double
    public var relative: Double
    public var vectorRelative: Double

    public init(absolute: Double, relative: Double, vectorRelative: Double = 0) {
        self.absolute = absolute
        self.relative = relative
        self.vectorRelative = vectorRelative
    }

    /// The starting point of plan layer 4 (course P035): 4e-5 absolute plus 8e-5 relative.
    public static let standard = CaptureTolerance(absolute: 4e-5, relative: 8e-5)
}

/// The comparison of one named vector.
public struct CaptureDifference: Sendable {
    public let name: String
    public let count: Int
    public let maxAbsoluteError: Double
    public let cosine: Double
    /// The largest magnitude in the reference vector.
    public let largestMagnitude: Double
    /// The element where the error, measured against what the tolerance allows there, is largest.
    public let worstIndex: Int
    public let referenceAtWorst: Float
    public let candidateAtWorst: Float
    /// The largest error as a multiple of what the tolerance allows at its element. 1 or less passes; a NaN is infinitely wrong.
    public let worstRatio: Double

    public var withinTolerance: Bool { worstRatio <= 1 }

    init(name: String, reference: [Float], candidate: [Float], tolerance: CaptureTolerance) {
        precondition(reference.count == candidate.count && !reference.isEmpty, "captures to compare must have equal, nonzero length")
        let metrics = ErrorMetrics(reference: reference, candidate: candidate)
        var largest = 0.0
        for value in reference where value.isFinite { largest = max(largest, abs(Double(value))) }
        var worst = 0
        var ratio = 0.0
        for index in reference.indices {
            let expected = Double(reference[index])
            let actual = Double(candidate[index])
            let element: Double
            if !expected.isFinite || !actual.isFinite {
                // Equal infinities agree; anything else involving a NaN or an infinity is wrong.
                element = expected == actual ? 0 : .infinity
            } else {
                let allowed = tolerance.absolute + tolerance.relative * abs(expected) + tolerance.vectorRelative * largest
                let error = abs(expected - actual)
                element = allowed > 0 ? error / allowed : (error == 0 ? 0 : .infinity)
            }
            if element > ratio {
                ratio = element
                worst = index
            }
        }
        self.name = name
        count = reference.count
        maxAbsoluteError = metrics.maxAbsoluteError
        cosine = metrics.cosine
        largestMagnitude = largest
        worstIndex = worst
        referenceAtWorst = reference[worst]
        candidateAtWorst = candidate[worst]
        worstRatio = ratio
    }
}

public enum CaptureError: Error, Equatable, CustomStringConvertible {
    case differentCount(reference: Int, candidate: Int)
    case differentName(index: Int, reference: String, candidate: String)
    case differentLength(name: String, reference: Int, candidate: Int)

    public var description: String {
        switch self {
        case .differentCount(let reference, let candidate):
            return "the reference produced \(reference) captures and the candidate \(candidate)"
        case .differentName(let index, let reference, let candidate):
            return "capture \(index) is '\(reference)' in the reference and '\(candidate)' in the candidate: the two did not run the same steps"
        case .differentLength(let name, let reference, let candidate):
            return "capture '\(name)' has \(reference) values in the reference and \(candidate) in the candidate"
        }
    }
}

/// The comparison of two lists of captures, in order.
public struct CaptureReport: Sendable {
    public let differences: [CaptureDifference]

    /// The first capture, in the order of computation, that is not within tolerance: the first kernel whose output is wrong.
    public var firstDivergence: CaptureDifference? { differences.first { !$0.withinTolerance } }

    public var isWithinTolerance: Bool { firstDivergence == nil }

    /// The worst `worstRatio` over all captures: how close to the limit the comparison came (below 1 is a pass).
    public var worstRatio: Double { differences.map(\.worstRatio).max() ?? 0 }

    /// The capture with the largest ratio.
    public var worst: CaptureDifference? { differences.max { $0.worstRatio < $1.worstRatio } }

    /// One sentence about the first divergence, or about the margin of a pass.
    public var summary: String {
        if let first = firstDivergence {
            let index = differences.firstIndex { $0.name == first.name } ?? 0
            return "first divergence at \(first.name) (capture \(index + 1) of \(differences.count)): element \(first.worstIndex) is "
                + "\(first.candidateAtWorst) on the candidate and \(first.referenceAtWorst) on the reference, "
                + "\(String(format: "%.1f", first.worstRatio)) times what the tolerance allows (cosine \(String(format: "%.6f", first.cosine)))"
        }
        guard let worst else { return "nothing to compare" }
        return "all \(differences.count) captures are within tolerance; the closest is \(worst.name) at "
            + "\(String(format: "%.3f", worst.worstRatio)) of the allowance (largest absolute error \(String(format: "%.3g", worst.maxAbsoluteError)))"
    }
}

/// Compares two runs of the same step, capture by capture. The two lists must hold the same names in the same order, and equal lengths.
public func compareCaptures(reference: [Capture], candidate: [Capture], tolerance: CaptureTolerance) throws -> CaptureReport {
    guard reference.count == candidate.count else {
        throw CaptureError.differentCount(reference: reference.count, candidate: candidate.count)
    }
    var differences: [CaptureDifference] = []
    differences.reserveCapacity(reference.count)
    for (index, pair) in zip(reference, candidate).enumerated() {
        let (expected, actual) = pair
        guard expected.name == actual.name else {
            throw CaptureError.differentName(index: index, reference: expected.name, candidate: actual.name)
        }
        guard expected.values.count == actual.values.count, !expected.values.isEmpty else {
            throw CaptureError.differentLength(name: expected.name, reference: expected.values.count, candidate: actual.values.count)
        }
        differences.append(CaptureDifference(name: expected.name, reference: expected.values, candidate: actual.values, tolerance: tolerance))
    }
    return CaptureReport(differences: differences)
}
