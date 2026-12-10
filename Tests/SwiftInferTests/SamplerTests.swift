// M4 tests, part 4: the sampler and its random numbers (P038).
//
// Expected numbers come from an independent Python implementation of SplitMix64 and from the lesson's worked example. The
// policy order is fixed (rank, top-k, softmax, top-p, renormalize, one draw), and each step has a test that fails if the
// order or the boundary rule changes.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M4 · sampler")
struct SamplerTests {
    // MARK: SplitMix64

    @Test("SplitMix64 gives the known sequence for seed 0 and seed 42 (computed by an independent implementation)")
    func splitMixKnownValues() {
        var zero = SeededGenerator(seed: 0)
        #expect([zero.next(), zero.next(), zero.next(), zero.next()]
            == [0xE220_A839_7B1D_CDAF, 0x6E78_9E6A_A1B9_65F4, 0x06C4_5D18_8009_454F, 0xF88B_B8A8_724C_81EC])
        var answer = SeededGenerator(seed: 42)
        #expect([answer.next(), answer.next(), answer.next(), answer.next()]
            == [0xBDD7_3226_2FEB_6E95, 0x28EF_E333_B266_F103, 0x4752_6757_130F_9F52, 0x581C_E1FF_0E4A_E394])
    }

    @Test("a draw is the top 53 bits of an output divided by 2^53: in [0, 1), and exactly the known values")
    func drawsAreUnitNumbers() {
        var generator = SeededGenerator(seed: 0)
        #expect(generator.nextUnit() == 0.8833108082136426)
        #expect(generator.nextUnit() == 0.43152799704850997)
        var many = SeededGenerator(seed: 9)
        for _ in 0..<10_000 {
            let value = many.nextUnit()
            #expect(value >= 0 && value < 1)
        }
    }

    // MARK: Greedy

    @Test("greedy picks the largest logit, the smallest token ID among equals, and draws nothing")
    func greedy() throws {
        var sampler = try Sampler(.greedy)
        let before = sampler.generator
        #expect(try sampler.sample([0.5, 3, -1, 3, 2]) == 1, "logits 3 and 3 tie: the smaller ID wins")
        #expect(try sampler.sample([-5]) == 0)
        #expect(try sampler.sample([1, 1, 1, 1]) == 0)
        #expect(sampler.generator == before, "greedy decoding never moves the generator")
        let trace = try sampler.sampleWithTrace([0, 9, 4])
        #expect(trace.token == 1 && trace.draw == nil && trace.candidates.count == 1 && trace.candidates[0].probability == 1)
    }

    @Test("greedy ignores top-k and top-p: they only filter a distribution that greedy does not draw from")
    func greedyIgnoresFilters() throws {
        var sampler = try Sampler(SamplingParams(temperature: 0, topK: 1, topP: 0.1, seed: 3))
        #expect(try sampler.sample([1, 5, 2]) == 1)
    }

    // MARK: The policy

    @Test("P038's worked example: logits [2, 1, 0] at temperature 1 have probabilities [0.6652, 0.2447, 0.0900]")
    func fullProbabilities() throws {
        var sampler = try Sampler(SamplingParams(temperature: 1, seed: 1))
        let trace = try sampler.sampleWithTrace([2, 1, 0])
        #expect(trace.candidates.map(\.token) == [0, 1, 2])
        for (candidate, expected) in zip(trace.candidates, [0.6652409557748218, 0.24472847105479764, 0.09003057317038046]) {
            #expect(abs(candidate.probability - expected) < 1e-12)
        }
    }

    @Test("top-k keeps a prefix and renormalizes: k = 2 gives [0.7311, 0.2689], and k = 1 still draws once")
    func topK() throws {
        var sampler = try Sampler(SamplingParams(temperature: 1, topK: 2, seed: 1))
        let trace = try sampler.sampleWithTrace([2, 1, 0])
        #expect(trace.candidates.map(\.token) == [0, 1])
        #expect(abs(trace.candidates[0].probability - 0.7310585786300049) < 1e-12)
        #expect(abs(trace.candidates[1].probability - 0.2689414213699951) < 1e-12)

        // k = 1 always gives the greedy token, but it is a stochastic call: it consumes one draw.
        var single = try Sampler(SamplingParams(temperature: 1, topK: 1, seed: 8))
        var reference = SeededGenerator(seed: 8)
        for _ in 0..<5 {
            #expect(try single.sample([1, 7, 3]) == 1)
            _ = reference.next()
        }
        #expect(single.generator == reference, "five stochastic calls advance the generator five times, whatever k keeps")
    }

    @Test("top-p keeps the shortest prefix that reaches p, and the token that crosses p stays (P038's boundary rule)")
    func topP() throws {
        // After top-k 2 the probabilities are [0.7311, 0.2689]. p = 0.8: 0.7311 < 0.8, so the second token crosses and stays.
        var wide = try Sampler(SamplingParams(temperature: 1, topK: 2, topP: 0.8, seed: 1))
        #expect(try wide.sampleWithTrace([2, 1, 0]).candidates.map(\.token) == [0, 1])
        // p = 0.7: the first token alone reaches it, and its probability is renormalized to 1.
        var narrow = try Sampler(SamplingParams(temperature: 1, topK: 2, topP: 0.7, seed: 1))
        let trace = try narrow.sampleWithTrace([2, 1, 0])
        #expect(trace.candidates.map(\.token) == [0] && trace.candidates[0].probability == 1)
    }

    @Test("top-p on a uniform distribution: the prefix grows exactly when p passes a multiple of 1/4")
    func topPBoundaries() throws {
        func kept(_ p: Double) throws -> [Int] {
            var sampler = try Sampler(SamplingParams(temperature: 1, topP: p, seed: 1))
            return try sampler.sampleWithTrace([1, 1, 1, 1]).candidates.map(\.token)
        }
        #expect(try kept(0.2) == [0])
        #expect(try kept(0.25) == [0], "0.25 is reached exactly by the first token")
        #expect(try kept(0.26) == [0, 1])
        #expect(try kept(0.5) == [0, 1])
        #expect(try kept(0.51) == [0, 1, 2])
        #expect(try kept(1) == [0, 1, 2, 3])
    }

    @Test("equal logits are ranked by token ID, whatever order they come in")
    func rankingTiesByID() throws {
        var sampler = try Sampler(SamplingParams(temperature: 1, seed: 1))
        #expect(try sampler.sampleWithTrace([5, 9, 5, 9, 1]).candidates.map(\.token) == [1, 3, 0, 2, 4])
    }

    @Test("temperature: a lower value sharpens the distribution and a higher one flattens it, without changing the ranking")
    func temperature() throws {
        var top: [Double] = []
        for temperature in [0.25, 1, 4] {
            var sampler = try Sampler(SamplingParams(temperature: temperature, seed: 1))
            let trace = try sampler.sampleWithTrace([2, 1, 0])
            #expect(trace.candidates.map(\.token) == [0, 1, 2])
            top.append(trace.candidates[0].probability)
        }
        #expect(top[0] > top[1] && top[1] > top[2], "the largest probability falls as the temperature rises: \(top)")
    }

    @Test("extreme logits stay finite: [10000, 0, -10000] has probabilities [1, 0, 0] and no NaN")
    func extremeLogits() throws {
        var sampler = try Sampler(SamplingParams(temperature: 1, seed: 1))
        let trace = try sampler.sampleWithTrace([10_000, 0, -10_000])
        #expect(trace.candidates.map(\.probability) == [1, 0, 0])
        #expect(trace.token == 0)
    }

    @Test("the draw picks the first candidate whose cumulative probability exceeds it, in ranked order")
    func drawSelectsByCumulativeProbability() throws {
        // Seed 0's first draw is 0.8833. Probabilities 0.5, 0.3, 0.2 have cumulative sums 0.5, 0.8, 1.0, so the draw falls in
        // the third. Seed 5's first draw is 0.3868, which falls in the first.
        let logits = [Float(log(0.5)), Float(log(0.3)), Float(log(0.2))]
        var third = try Sampler(SamplingParams(temperature: 1, seed: 0))
        let traceThird = try third.sampleWithTrace(logits)
        #expect(traceThird.draw == 0.8833108082136426 && traceThird.token == 2)
        var first = try Sampler(SamplingParams(temperature: 1, seed: 5))
        #expect(try first.sample(logits) == 0)
    }

    @Test("every one of 50,000 draws lands in the interval of the token it picks, and many fall just below each boundary")
    func drawsLandInsideTheirIntervals() throws {
        // Probabilities 0.5, 0.3, 0.2 in ranked order give the intervals [0, 0.5), [0.5, 0.8) and [0.8, 1). A boundary that sat a
        // thousandth too low would move about one draw in a thousand, which no test of a few draws and no frequency count
        // would see; comparing each draw with its own interval does.
        let logits = [Float(log(0.5)), Float(log(0.3)), Float(log(0.2))]
        let upper = [0.5, 0.8, 1.0]
        var sampler = try Sampler(SamplingParams(temperature: 1, seed: 77))
        var nearBoundary = [0, 0]
        for _ in 0..<50_000 {
            let trace = try sampler.sampleWithTrace(logits)
            let draw = try #require(trace.draw)
            let expected = upper.firstIndex { draw < $0 } ?? upper.count - 1
            #expect(trace.token == expected, "draw \(draw) picked token \(trace.token)")
            if draw >= 0.498 && draw < 0.5 { nearBoundary[0] += 1 }
            if draw >= 0.798 && draw < 0.8 { nearBoundary[1] += 1 }
        }
        // The check is blind to a boundary that is slightly off if no draw comes close to it (about 100 are expected).
        #expect(nearBoundary[0] >= 50 && nearBoundary[1] >= 50, "draws within 0.002 below the two boundaries: \(nearBoundary)")
    }

    @Test("the frequencies of 20,000 seeded draws match the probabilities")
    func frequencies() throws {
        let logits = [Float(log(1.0)), Float(log(2.0)), Float(log(3.0))]            // probabilities 1/6, 2/6, 3/6
        var sampler = try Sampler(SamplingParams(temperature: 1, seed: 123))
        var counts = [0, 0, 0]
        for _ in 0..<20_000 { counts[try sampler.sample(logits)] += 1 }
        for (count, expected) in zip(counts, [1.0 / 6, 2.0 / 6, 3.0 / 6]) {
            #expect(abs(Double(count) / 20_000 - expected) < 0.015, "counts \(counts)")
        }
    }

    // MARK: Reproducibility

    @Test("equal seeds give equal sequences; a different seed gives a different one")
    func seeds() throws {
        let logits = [Float](repeating: 0, count: 50)
        func run(_ seed: UInt64) throws -> [Int] {
            var sampler = try Sampler(SamplingParams(temperature: 1, seed: seed))
            return try (0..<30).map { _ in try sampler.sample(logits) }
        }
        #expect(try run(7) == run(7))
        #expect(try run(7) != run(8))
    }

    @Test("extra calls move the stream: inserting one call changes everything after it, not before (P038's call-order experiment)")
    func callOrder() throws {
        let logits = [Float](repeating: 0, count: 50)
        var plain = try Sampler(SamplingParams(temperature: 1, seed: 2))
        var extra = try Sampler(SamplingParams(temperature: 1, seed: 2))
        let first = try plain.sample(logits), firstExtra = try extra.sample(logits)
        #expect(first == firstExtra)
        _ = try extra.sample(logits)                      // the extra call
        let afterPlain = try (0..<10).map { _ in try plain.sample(logits) }
        let afterExtra = try (0..<10).map { _ in try extra.sample(logits) }
        #expect(afterPlain != afterExtra)
    }

    // MARK: Validation

    @Test("invalid logits are errors: empty, NaN, infinite")
    func invalidLogits() throws {
        var sampler = try Sampler(.greedy)
        #expect(throws: SamplingError.emptyLogits) { try sampler.sample([]) }
        #expect(throws: SamplingError.nonFiniteLogit(index: 1)) { try sampler.sample([1, .nan, 2]) }
        #expect(throws: SamplingError.nonFiniteLogit(index: 0)) { try sampler.sample([.infinity, 2]) }
        #expect(throws: SamplingError.nonFiniteLogit(index: 2)) { try sampler.sample([1, 2, -.infinity]) }
        var stochastic = try Sampler(SamplingParams(temperature: 1))
        #expect(throws: SamplingError.nonFiniteLogit(index: 0)) { try stochastic.sample([.nan]) }
    }

    @Test("invalid parameters are refused when the sampler is made: temperature, top-k, top-p")
    func invalidParameters() {
        // Negative temperatures of every size, down to the smallest one: a bound that is a little off (above -1, say) would let
        // the small ones through, and a negative temperature turns the ranking upside down.
        for temperature in [-1.0, -0.5, -1e-9, -Double.leastNonzeroMagnitude, .nan, .infinity, -.infinity] {
            #expect(throws: SamplingError.self) { try Sampler(SamplingParams(temperature: temperature)) }
        }
        for topK in [0, -3] {
            #expect(throws: SamplingError.invalidTopK(topK)) { try Sampler(SamplingParams(temperature: 1, topK: topK)) }
        }
        for topP in [0.0, -0.1, 1.01, .nan] {
            #expect(throws: SamplingError.self) { try Sampler(SamplingParams(temperature: 1, topP: topP)) }
        }
    }

    @Test("a top-k larger than the vocabulary keeps everything")
    func topKBeyondTheVocabulary() throws {
        var sampler = try Sampler(SamplingParams(temperature: 1, topK: 1_000, seed: 1))
        #expect(try sampler.sampleWithTrace([1, 2, 3]).candidates.count == 3)
    }
}
