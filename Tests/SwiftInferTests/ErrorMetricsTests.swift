// M2 tests, part 4: the four error metrics of the course's P034, each shown on a case that only it can see.
//
// Cosine ignores overall scale, max error finds one outlier, RMSE measures typical size, and argmax says whether a
// decision survives. A comparison that looks at just one of them can be fooled; these tests are the reasons why.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M2 · error metrics")
struct ErrorMetricsTests {
    @Test("identical vectors: cosine 1, no error, the same argmax")
    func identical() {
        let v: [Float] = [0.5, -1.25, 3, 0, 2.5]
        let metrics = ErrorMetrics(reference: v, candidate: v)
        #expect(abs(metrics.cosine - 1) < 1e-15)
        #expect(metrics.maxAbsoluteError == 0 && metrics.rmse == 0)
        #expect(metrics.referenceArgmax == 2 && metrics.candidateArgmax == 2 && metrics.argmaxAgrees)
    }

    @Test("P034's worked example, [1, 2] against [1, 1], computed by hand")
    func courseExample() {
        // cosine = (1*1 + 2*1) / (sqrt(5) * sqrt(2)) = 3 / sqrt(10); max error = |2 - 1| = 1;
        // RMSE = sqrt(((1-1)^2 + (2-1)^2) / 2) = sqrt(1/2).
        let metrics = ErrorMetrics(reference: [1, 2], candidate: [1, 1])
        #expect(abs(metrics.cosine - 3 / 10.0.squareRoot()) < 1e-15)
        #expect(metrics.maxAbsoluteError == 1)
        #expect(abs(metrics.rmse - 0.5.squareRoot()) < 1e-15)
        // The argmax of [1, 2] is index 1. The argmax of [1, 1] is a tie, which the first-maximum rule gives to index 0, so
        // the two argmaxes differ. (The course's text calls index 1 the argmax of [1, 1], which contradicts the rule it states.)
        #expect(metrics.referenceArgmax == 1 && metrics.candidateArgmax == 0)
        #expect(!metrics.argmaxAgrees)
    }

    @Test("a tie goes to the first index")
    func ties() {
        #expect(ErrorMetrics.firstMaximum([1, 1]) == 0)
        #expect(ErrorMetrics.firstMaximum([1, 3, 3]) == 1)
        #expect(ErrorMetrics.firstMaximum([3, 3, 1]) == 0)
        #expect(ErrorMetrics.firstMaximum([-2, -1, -1]) == 1)
        #expect(ErrorMetrics(reference: [1, 1], candidate: [1, 1]).argmaxAgrees)
    }

    @Test("cosine does not see a change of scale, the other metrics do")
    func scaleBlindness() {
        let metrics = ErrorMetrics(reference: [1, 2, 3], candidate: [3, 6, 9])
        #expect(abs(metrics.cosine - 1) < 1e-15)
        #expect(metrics.maxAbsoluteError == 6)
        #expect(abs(metrics.rmse - (56.0 / 3).squareRoot()) < 1e-15)       // errors 2, 4, 6: (4 + 16 + 36) / 3
        #expect(metrics.argmaxAgrees)
    }

    @Test("argmax can agree while the vectors are far apart")
    func argmaxIsNotEnough() {
        let metrics = ErrorMetrics(reference: [0, 10, 0, 0], candidate: [5, 6, 5, 5])
        #expect(metrics.argmaxAgrees)
        #expect(metrics.maxAbsoluteError == 5)
        #expect(abs(metrics.rmse - (91.0 / 4).squareRoot()) < 1e-15)       // errors 5, 4, 5, 5
        #expect(abs(metrics.cosine - 60 / (10 * 111.0.squareRoot())) < 1e-15)
    }

    @Test("one wrong element is plain in the max error and faint in the RMSE")
    func oneOutlier() {
        let reference = (0..<1024).map { Float($0 % 7) * 0.25 }
        var candidate = reference
        candidate[300] += 1
        let metrics = ErrorMetrics(reference: reference, candidate: candidate)
        #expect(metrics.maxAbsoluteError == 1)
        #expect(metrics.rmse == 1.0 / 32)                                   // sqrt(1 / 1024), exactly
        #expect(metrics.cosine > 0.999)
    }

    @Test("zero vectors: two of them agree perfectly, one against a nonzero vector shares no direction")
    func zeroVectors() {
        let zeros = [Float](repeating: 0, count: 4)
        #expect(ErrorMetrics(reference: zeros, candidate: zeros).cosine == 1)
        #expect(ErrorMetrics(reference: zeros, candidate: [0, 1, 0, 0]).cosine == 0)
        #expect(ErrorMetrics(reference: [0, 1, 0, 0], candidate: zeros).cosine == 0)
    }

    @Test("a NaN poisons every number and is never the argmax, so it cannot pass as agreement")
    func notANumber() {
        let metrics = ErrorMetrics(reference: [1, 2, 0.5], candidate: [.nan, 2, 0.5])
        #expect(metrics.cosine.isNaN && metrics.maxAbsoluteError.isNaN && metrics.rmse.isNaN)
        #expect(metrics.hasNaN && !metrics.argmaxAgrees)
        // Even though the candidate's largest real value is at the right index.
        #expect(metrics.candidateArgmax == metrics.referenceArgmax)
        // A threshold test is false for NaN, which is the safe direction.
        #expect(!(metrics.maxAbsoluteError <= 1e9))
        #expect(ErrorMetrics.firstMaximum([.nan, 1, 2]) == 2)
        #expect(ErrorMetrics.firstMaximum([.nan, .nan]) == 0)
        // The error stays NaN when a later element is fine.
        #expect(ErrorMetrics(reference: [1, 2, 3], candidate: [.nan, 2, 3]).maxAbsoluteError.isNaN)
        // Against a zero vector, whose cosine is otherwise defined as 0, a NaN still shows.
        let fromZero = ErrorMetrics(reference: [0, 0], candidate: [.nan, 0])
        #expect(fromZero.cosine.isNaN && fromZero.maxAbsoluteError.isNaN && fromZero.rmse.isNaN && !fromZero.argmaxAgrees)
    }
}
