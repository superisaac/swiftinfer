// SeededGenerator: the pseudo-random numbers behind sampling, reproducible from one seed.
//
// Course: P038. SplitMix64, a small well-known generator: one 64-bit state, advanced by a fixed odd constant, then mixed by two
// multiply-xorshift rounds. The same seed gives the same sequence on every machine and every run, which is what makes a
// sampled generation something a test can pin down. It is not a cryptographic generator.
//
// A draw in [0, 1) takes the top 53 bits of one output and divides by 2^53, so every value is exactly representable in a Double:
//
//     u = (next() >> 11) / 2^53

public struct SeededGenerator: RandomNumberGenerator, Equatable, Sendable {
    public private(set) var state: UInt64

    public init(seed: UInt64) {
        state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A number in [0, 1) with 53 random bits.
    public mutating func nextUnit() -> Double {
        Double(next() >> 11) / 9_007_199_254_740_992       // 2^53
    }
}
