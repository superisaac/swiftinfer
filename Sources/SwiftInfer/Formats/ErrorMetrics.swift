// How far apart are two vectors? Four numbers, because no single one tells the whole story.
//
// Course: P034 (quantization error propagation). A difference at the last token does not say what caused it:
// weight approximation accumulates smoothly, while a wrong nibble order or scale association causes a large, systematic
// difference. The four metrics look at different failure modes:
//
//   cosine similarity  does the vector point the same way? Insensitive to overall scale.
//   max absolute error one outlier. This is what a single wrong element looks like.
//   RMSE               the typical size of the difference (the energy of the error).
//   argmax agreement   does a decision (the next token, an expert) come out the same? It can hold while RMSE moves.
//
// All sums run in Double. Inputs are expected to be finite; a NaN poisons the numeric metrics rather than being hidden.

public struct ErrorMetrics: Equatable, Sendable {
    public let cosine: Double
    public let maxAbsoluteError: Double
    public let rmse: Double
    public let referenceArgmax: Int
    public let candidateArgmax: Int
    /// Either vector holds a NaN. The three numeric metrics are then NaN too, and `argmaxAgrees` is false.
    public let hasNaN: Bool

    /// Both vectors pick the same index, and neither holds a NaN: a decision taken from NaNs is not a decision.
    public var argmaxAgrees: Bool { !hasNaN && referenceArgmax == candidateArgmax }

    /// Compares `candidate` with `reference`. Both must have the same, nonzero length.
    ///
    /// Two zero vectors have cosine 1 (they agree perfectly), and a zero vector against a nonzero one has cosine 0.
    /// Ties for the maximum resolve to the first index, so `[1, 1]` has argmax 0 (the course's P034 states this rule;
    /// its worked example, which calls index 1 the argmax of `[1, 1]`, does not follow it).
    public init(reference: [Float], candidate: [Float]) {
        precondition(reference.count == candidate.count && !reference.isEmpty, "metrics need two vectors of equal, nonzero length")
        var dot = 0.0, referenceNorm = 0.0, candidateNorm = 0.0, maxError = 0.0, squares = 0.0
        for (a, b) in zip(reference, candidate) {
            let a = Double(a), b = Double(b)
            dot += a * b
            referenceNorm += a * a
            candidateNorm += b * b
            let error = abs(a - b)
            if error > maxError || error.isNaN { maxError = error }
            squares += (a - b) * (a - b)
        }
        if referenceNorm.isNaN || candidateNorm.isNaN {
            cosine = .nan                                   // also against a zero vector, whose cosine is otherwise defined
        } else if referenceNorm == 0 || candidateNorm == 0 {
            cosine = referenceNorm == candidateNorm ? 1 : 0
        } else {
            cosine = dot / (referenceNorm.squareRoot() * candidateNorm.squareRoot())
        }
        maxAbsoluteError = maxError
        rmse = (squares / Double(reference.count)).squareRoot()
        referenceArgmax = ErrorMetrics.firstMaximum(reference)
        candidateArgmax = ErrorMetrics.firstMaximum(candidate)
        hasNaN = reference.contains { $0.isNaN } || candidate.contains { $0.isNaN }
    }

    /// The index of the first largest element. A NaN is never the largest (it compares false with everything, so
    /// without this rule a NaN at index 0 would win by default); an all-NaN vector gives 0.
    static func firstMaximum(_ values: [Float]) -> Int {
        var best: Int?
        for index in values.indices where !values[index].isNaN {
            if best == nil || values[index] > values[best!] { best = index }
        }
        return best ?? 0
    }
}
