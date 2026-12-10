// Sampler: from the model's logits to the next token.
//
// Course: P038 (logits and sampling), P009 (stable softmax), P034 (near ties). Plan section 7.9.
//
// The policy is a fixed order, because changing the order changes the policy and two engines that disagree on it diverge on
// the first token even with identical logits (P038):
//
//     rank by (logit descending, token ID ascending)
//       -> keep the top-k prefix
//       -> temperature-scaled stable softmax over what is kept
//       -> keep the shortest prefix whose probability reaches top-p (the token that crosses the threshold stays)
//       -> renormalize
//       -> one seeded draw, taken against the cumulative probabilities in ranked order
//
// Greedy (temperature 0) is a separate mode, not a division by zero: it picks the largest logit, the smallest ID among equals,
// and draws nothing, so it never moves the generator. A stochastic call draws exactly once, even when only one candidate is
// left, so the generator advances by the same amount whatever the filters keep.
//
// This is *not* llama.cpp's sampler chain, which orders its steps differently. The two agree for greedy decoding, which is
// what the external comparison uses (plan layer 8).

import Foundation

public enum SamplingError: Error, Equatable, CustomStringConvertible {
    case emptyLogits
    case nonFiniteLogit(index: Int)
    case invalidTemperature(Double)
    case invalidTopK(Int)
    case invalidTopP(Double)

    public var description: String {
        switch self {
        case .emptyLogits:
            return "there are no logits to sample from"
        case .nonFiniteLogit(let index):
            return "logit \(index) is NaN or infinite; the model produced an invalid result"
        case .invalidTemperature(let value):
            return "temperature \(value) is invalid: it must be 0 (greedy) or a positive number"
        case .invalidTopK(let value):
            return "top-k \(value) is invalid: it must be at least 1 (leave it out to keep every token)"
        case .invalidTopP(let value):
            return "top-p \(value) is invalid: it must be above 0 and at most 1"
        }
    }
}

public struct SamplingParams: Equatable, Sendable {
    /// 0 means greedy. Above 0 divides the logits before the softmax: low values sharpen, high values flatten.
    public var temperature: Double
    /// Keep only this many highest-ranked tokens. nil keeps all.
    public var topK: Int?
    /// Keep the smallest top set whose probability reaches this. nil keeps all.
    public var topP: Double?
    public var seed: UInt64

    public init(temperature: Double = 0, topK: Int? = nil, topP: Double? = nil, seed: UInt64 = 0) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.seed = seed
    }

    public static let greedy = SamplingParams()

    func validate() throws {
        guard temperature.isFinite, temperature >= 0 else { throw SamplingError.invalidTemperature(temperature) }
        if let topK, topK < 1 { throw SamplingError.invalidTopK(topK) }
        if let topP, !(topP.isFinite && topP > 0 && topP <= 1) { throw SamplingError.invalidTopP(topP) }
    }
}

/// What a sampling call decided, for tests and diagnostics (P038's trace).
public struct SamplingTrace: Equatable, Sendable {
    public let token: Int
    /// The tokens that were still candidates when the draw was made, best first, with their renormalized probabilities.
    public let candidates: [(token: Int, probability: Double)]
    /// The number in [0, 1) that was drawn. nil for greedy decoding, which draws nothing.
    public let draw: Double?

    public static func == (lhs: SamplingTrace, rhs: SamplingTrace) -> Bool {
        lhs.token == rhs.token && lhs.draw == rhs.draw && lhs.candidates.count == rhs.candidates.count
            && zip(lhs.candidates, rhs.candidates).allSatisfy { $0.token == $1.token && $0.probability == $1.probability }
    }
}

public struct Sampler: Sendable {
    public let params: SamplingParams
    public private(set) var generator: SeededGenerator

    public init(_ params: SamplingParams) throws {
        try params.validate()
        self.params = params
        generator = SeededGenerator(seed: params.seed)
    }

    /// The next token. Throws on empty logits or a NaN or infinity in them.
    public mutating func sample(_ logits: [Float]) throws -> Int {
        try sampleWithTrace(logits).token
    }

    public mutating func sampleWithTrace(_ logits: [Float]) throws -> SamplingTrace {
        guard !logits.isEmpty else { throw SamplingError.emptyLogits }
        if let bad = logits.firstIndex(where: { !$0.isFinite }) { throw SamplingError.nonFiniteLogit(index: bad) }

        if params.temperature == 0 { return greedy(logits) }

        // Rank: larger logit first, and the smaller ID first among equal logits.
        var ranked = Array(logits.indices)
        ranked.sort { logits[$0] != logits[$1] ? logits[$0] > logits[$1] : $0 < $1 }
        if let topK = params.topK, topK < ranked.count { ranked.removeSubrange(topK...) }

        // Stable softmax of the kept candidates at the given temperature (P009).
        let scaled = ranked.map { Double(logits[$0]) / params.temperature }
        var probabilities = cpuSoftmax(scaled)

        // Top-p: the shortest prefix whose cumulative probability reaches p. The token that crosses it is kept.
        if let topP = params.topP {
            var cumulative = 0.0
            var keep = probabilities.count
            for (index, probability) in probabilities.enumerated() {
                cumulative += probability
                if cumulative >= topP { keep = index + 1; break }
            }
            ranked.removeSubrange(keep...)
            probabilities.removeSubrange(keep...)
        }

        // Renormalize what is left, then draw once.
        let total = probabilities.reduce(0, +)
        probabilities = probabilities.map { $0 / total }
        let draw = generator.nextUnit()
        var cumulative = 0.0
        var chosen = ranked.count - 1                    // the last candidate absorbs rounding at the top of the range
        for (index, probability) in probabilities.enumerated() {
            cumulative += probability
            if draw < cumulative { chosen = index; break }
        }
        return SamplingTrace(
            token: ranked[chosen], candidates: zip(ranked, probabilities).map { (token: $0, probability: $1) }, draw: draw)
    }

    /// The largest logit, the smallest ID among equals. One pass, no sort, no draw.
    private func greedy(_ logits: [Float]) -> SamplingTrace {
        var best = 0
        for index in 1..<logits.count where logits[index] > logits[best] { best = index }
        return SamplingTrace(token: best, candidates: [(token: best, probability: 1)], draw: nil)
    }
}
