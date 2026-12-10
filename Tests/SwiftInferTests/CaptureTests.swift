// M5 tests, part 3: named captures and the first-divergence report (course P042; plan 7.5, 7.8, verification layer 5).
//
// The report is what tells a person which kernel is wrong, so the arithmetic of the allowance and the rule "first, not worst"
// are tested with numbers that are exact in binary (powers of two), and the names are tested against the CPU model's own run.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M5 · Named captures and the first-divergence report")
struct CaptureTests {
    // MARK: Names

    @Test("a dense decoder produces 3 + 9 per layer captures, named as llama.cpp names them, with the layer after a dash")
    func names() {
        let names = CaptureName.sequence(layerCount: 3)
        #expect(names.count == 3 + 9 * 3 && Set(names).count == names.count, "no repeats")
        #expect(names.first == "inp_embd" && names.last == "result_output")
        #expect(Array(names[1..<10]) == ["attn_norm-0", "Qcur-0", "Kcur-0", "Vcur-0", "attn_context-0", "ffn_inp-0", "ffn_norm-0", "ffn_act-0", "l_out-0"])
        #expect(names[10] == "attn_norm-1" && names[names.count - 2] == "result_norm")
        #expect(CaptureName.sequence(layerCount: 0) == ["inp_embd", "result_norm", "result_output"])
    }

    @Test("a log keeps what it is given, in order, as copies")
    func log() {
        let log = CaptureLog()
        var values: [Float] = [1, 2]
        log.record("a", values)
        values[0] = 9
        log.record("b", [3])
        #expect(log.captures.map(\.name) == ["a", "b"])
        #expect(log.captures[0].values == [1, 2], "a later change to the array does not reach the log")
    }

    // MARK: The CPU model's side

    @Test("the CPU model reports every named intermediate once, in order, with the lengths the model has, and capturing changes no logit")
    func cpuCaptures() throws {
        let spec = TinyModelSpec(blocks: 3)
        let weights = try TinyModel(spec).weights()
        var observed = try CPUModel(weights: weights, capacity: 4)
        var plain = try CPUModel(weights: weights, capacity: 4)
        let log = CaptureLog()
        let logits = try observed.step(token: 5, position: 0, capture: log.record)
        #expect(logits == (try plain.step(token: 5, position: 0)), "bit for bit")

        #expect(log.captures.map(\.name) == CaptureName.sequence(layerCount: 3))
        let width: [String: Int] = [
            "inp_embd": 32, "attn_norm": 32, "Qcur": spec.queryWidth, "Kcur": spec.keyValueWidth, "Vcur": spec.keyValueWidth,
            "attn_context": spec.queryWidth, "ffn_inp": 32, "ffn_norm": 32, "ffn_act": 64, "l_out": 32, "result_norm": 32, "result_output": 40,
        ]
        for capture in log.captures {
            let family = String(capture.name.split(separator: "-").first ?? "")
            #expect(capture.values.count == width[family], "\(capture.name) has \(capture.values.count) values")
            #expect(capture.values.allSatisfy { $0.isFinite }, "\(capture.name)")
        }
        #expect(log.captures.last?.values == logits, "result_output is the logits")

        // The names are attached to the right values: each norm capture is the norm of the capture before it.
        func capture(_ name: String) -> [Float] { log.captures.first { $0.name == name }!.values }
        let layer0 = weights.layers[0]
        #expect(capture("attn_norm-0") == cpuRMSNorm(capture("inp_embd"), weight: layer0.attentionNorm, epsilon: weights.config.rmsEpsilon))
        #expect(capture("ffn_norm-0") == cpuRMSNorm(capture("ffn_inp-0"), weight: layer0.feedForwardNorm, epsilon: weights.config.rmsEpsilon))
        #expect(capture("result_norm") == cpuRMSNorm(capture("l_out-2"), weight: weights.outputNorm, epsilon: weights.config.rmsEpsilon))
        #expect(capture("l_out-0") != capture("ffn_inp-0"), "the feed-forward changed the stream")
        #expect(capture("ffn_inp-1") != capture("l_out-0"), "the attention of layer 1 changed the stream")
        // Position 0 has nothing to rotate: Qcur and Kcur are the raw projections there, so they differ from the position-3 ones.
        var later = try CPUModel(weights: weights, capacity: 4)
        let laterLog = CaptureLog()
        for position in 0..<3 { _ = try later.step(token: 5, position: position) }
        _ = try later.step(token: 5, position: 3, capture: laterLog.record)
        #expect(laterLog.captures.first { $0.name == "Qcur-0" }!.values != capture("Qcur-0"))
    }

    // MARK: The comparison

    /// Powers of two, so that every sum below is exact: reference [8, 0.5], largest magnitude 8.
    private static let tolerance = CaptureTolerance(absolute: 0.0625, relative: 0.125, vectorRelative: 0.03125)

    private static func difference(_ candidate: [Float], _ tolerance: CaptureTolerance = tolerance) -> CaptureDifference {
        CaptureDifference(name: "x", reference: [8, 0.5], candidate: candidate, tolerance: tolerance)
    }

    @Test("the allowance is absolute + relative * |reference| + vectorRelative * the largest |reference|; exactly the allowance passes")
    func allowance() {
        // Element 0: 0.0625 + 0.125 * 8 + 0.03125 * 8 = 1.3125. Element 1: 0.0625 + 0.125 * 0.5 + 0.25 = 0.375.
        #expect(Self.difference([8, 0.5]).worstRatio == 0 && Self.difference([8, 0.5]).withinTolerance)

        let atFirst = Self.difference([8 + 1.3125, 0.5])
        #expect(atFirst.worstRatio == 1 && atFirst.withinTolerance && atFirst.worstIndex == 0)
        let atSecond = Self.difference([8, 0.5 - 0.375])
        #expect(atSecond.worstRatio == 1 && atSecond.withinTolerance && atSecond.worstIndex == 1)

        let double = Self.difference([8 + 2.625, 0.5])
        #expect(double.worstRatio == 2 && !double.withinTolerance && double.worstIndex == 0)
        #expect(double.referenceAtWorst == 8 && double.candidateAtWorst == 10.625 && double.largestMagnitude == 8)
        #expect(double.maxAbsoluteError == 2.625)

        // When both elements are wrong, the worst is the one with the larger ratio wherever it is, not the first one that is wrong.
        let laterIsWorse = Self.difference([8 + 0.65625, 0.5 + 0.28125])     // ratios 0.5 and 0.75
        #expect(laterIsWorse.worstRatio == 0.75 && laterIsWorse.worstIndex == 1 && laterIsWorse.candidateAtWorst == 0.78125)
        let earlierIsWorse = Self.difference([8 + 0.984375, 0.5 + 0.1875])   // ratios 0.75 and 0.5
        #expect(earlierIsWorse.worstRatio == 0.75 && earlierIsWorse.worstIndex == 0 && earlierIsWorse.candidateAtWorst == 8.984375)

        // Each of the three terms is in the sum: without the vector term the small element allows only 0.125.
        let noVector = CaptureTolerance(absolute: 0.0625, relative: 0.125)
        #expect(Self.difference([8, 0.5 + 0.375], noVector).worstRatio == 3)
        // Without the relative term the large element allows only 0.0625 + 0.25.
        let noRelative = CaptureTolerance(absolute: 0.0625, relative: 0, vectorRelative: 0.03125)
        #expect(Self.difference([8 + 1.3125, 0.5], noRelative).worstRatio == 1.3125 / 0.3125)
        // Without the absolute term the small element allows 0.0625 + 0.25.
        let noAbsolute = CaptureTolerance(absolute: 0, relative: 0.125, vectorRelative: 0.03125)
        #expect(Self.difference([8, 0.5 + 0.3125], noAbsolute).worstRatio == 1)
    }

    @Test("a NaN is infinitely wrong, equal infinities agree, and a zero allowance accepts only equal values")
    func nonFinite() {
        #expect(Self.difference([.nan, 0.5]).worstRatio == .infinity && Self.difference([8, .nan]).worstIndex == 1)
        #expect(!Self.difference([.nan, 0.5]).withinTolerance)
        let infinite = CaptureDifference(name: "x", reference: [.infinity, 1], candidate: [.infinity, 1], tolerance: Self.tolerance)
        #expect(infinite.withinTolerance && infinite.worstRatio == 0)
        let opposite = CaptureDifference(name: "x", reference: [.infinity], candidate: [-.infinity], tolerance: Self.tolerance)
        #expect(!opposite.withinTolerance)
        let reference = CaptureDifference(name: "x", reference: [.nan], candidate: [1], tolerance: Self.tolerance)
        #expect(!reference.withinTolerance, "a NaN in the reference is not a pass either")

        let none = CaptureTolerance(absolute: 0, relative: 0)
        #expect(Self.difference([8, 0.5], none).withinTolerance)
        #expect(Self.difference([8, 0.5 + 1e-6], none).worstRatio == .infinity)
    }

    private static func captures(_ rows: [(String, [Float])]) -> [Capture] {
        rows.map { name, values in
            let log = CaptureLog()
            log.record(name, values)
            return log.captures[0]
        }
    }

    @Test("the report names the first capture that is out of tolerance, not the worst one, and says how far into the step it is")
    func firstDivergence() throws {
        let reference = Self.captures([("a", [1, 2]), ("b", [1, 2]), ("c", [1, 2])])
        // "b" is a little wrong, "c" is very wrong: everything after the first wrong kernel is infected, so "b" is the answer.
        let candidate = Self.captures([("a", [1, 2]), ("b", [1, 2.5]), ("c", [100, 2])])
        let tolerance = CaptureTolerance(absolute: 0.125, relative: 0)
        let report = try compareCaptures(reference: reference, candidate: candidate, tolerance: tolerance)
        #expect(report.firstDivergence?.name == "b" && report.worst?.name == "c" && !report.isWithinTolerance)
        #expect(report.differences.map(\.name) == ["a", "b", "c"])
        #expect(report.summary.contains("first divergence at b (capture 2 of 3)"), "\(report.summary)")
        #expect(report.summary.contains("element 1") && report.summary.contains("2.5") , "\(report.summary)")

        let same = try compareCaptures(reference: reference, candidate: reference, tolerance: tolerance)
        #expect(same.isWithinTolerance && same.firstDivergence == nil && same.worstRatio == 0)
        #expect(same.summary.contains("all 3 captures are within tolerance"), "\(same.summary)")
    }

    @Test("lists that cannot be compared are typed errors: another count, another name, another length, an empty vector")
    func mismatches() {
        let reference = Self.captures([("a", [1, 2]), ("b", [1, 2])])
        func attempt(_ candidate: [Capture]) -> CaptureError? {
            do {
                _ = try compareCaptures(reference: reference, candidate: candidate, tolerance: .standard)
                return nil
            } catch let error as CaptureError {
                return error
            } catch {
                Issue.record("untyped error \(error)")
                return nil
            }
        }
        #expect(attempt(Self.captures([("a", [1, 2])])) == .differentCount(reference: 2, candidate: 1))
        #expect(attempt(Self.captures([("a", [1, 2]), ("x", [1, 2])])) == .differentName(index: 1, reference: "b", candidate: "x"))
        #expect(attempt(Self.captures([("a", [1, 2]), ("b", [1, 2, 3])])) == .differentLength(name: "b", reference: 2, candidate: 3))
        let empty = Self.captures([("a", []), ("b", [])])
        #expect(throws: CaptureError.differentLength(name: "a", reference: 2, candidate: 0)) {
            try compareCaptures(reference: reference, candidate: empty, tolerance: .standard)
        }
        // Two empty vectors have nothing to compare, which is as much a fault as two lengths that differ.
        #expect(throws: CaptureError.differentLength(name: "a", reference: 0, candidate: 0)) {
            try compareCaptures(reference: empty, candidate: empty, tolerance: .standard)
        }
        for error in [CaptureError.differentCount(reference: 2, candidate: 1), .differentName(index: 1, reference: "b", candidate: "x"),
                      .differentLength(name: "b", reference: 2, candidate: 3)] {
            #expect(!error.description.isEmpty)
        }
    }
}
