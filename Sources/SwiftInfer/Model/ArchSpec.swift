// ArchSpec: the few places where architectures that share the decoder skeleton differ.
//
// Course: P035 (the block is the same for every dense decoder), P015 (RoPE). Plan decision D9: a new architecture is one small
// struct of flags and one golden test, not new control flow.
//
// M4 knows one architecture, `llama`. M7 adds `olmoe`, which brings the three flags it needs: NEOX RoPE, a whole-vector QK-norm,
// and a mixture-of-experts feed-forward with a softmax router and no renormalization of the top-k weights (plan 4.4). A field is
// added when the code that reads it exists and is tested, not before.

/// How RoPE pairs the features of one head (plan C6). The two styles rotate the same angles, so they differ only in which
/// two features share an angle, and a model trained with one gives garbage with the other.
public enum RopeStyle: String, Equatable, Sendable {
    /// Adjacent pairs `(2i, 2i + 1)`: llama.cpp's `NORM`, used by `llama` (the converter permutes Q and K rows to match).
    case norm
    /// Pairs offset by half the rotary width `(i, i + n/2)`: llama.cpp's `NEOX`, used by `olmoe`, `qwen2`, `qwen3`.
    case neox
}

/// Where the QK-norm sits (plan C7). `none` is the dense `llama` block.
public enum QKNormKind: String, Equatable, Sendable {
    case none
    /// One RMSNorm over the whole concatenated query (or key) vector, with a weight of that width. llama.cpp's `olmoe` graph
    /// normalizes the 2-D tensor before reshaping it into heads, which is this.
    case wholeVector
}

public struct ArchSpec: Equatable, Sendable {
    /// The value of `general.architecture`, and the prefix of every hyperparameter key (`llama.block_count`).
    public let name: String
    public let ropeStyle: RopeStyle
    public let qkNorm: QKNormKind
    /// The feed-forward is a softmax router and `expert_used_count` expert FFNs per token (plan 4.4).
    public let hasExperts: Bool
    /// Divide the top-k weights by their sum. olmoe does not (llama.cpp passes `norm_w = false` for it); Mixtral does.
    public let renormalizeExpertWeights: Bool

    public static let llama = ArchSpec(name: "llama", ropeStyle: .norm, qkNorm: .none, hasExperts: false, renormalizeExpertWeights: false)
    public static let olmoe = ArchSpec(name: "olmoe", ropeStyle: .neox, qkNorm: .wholeVector, hasExperts: true, renormalizeExpertWeights: false)

    /// Every architecture this build can run.
    public static let supported: [ArchSpec] = [.llama, .olmoe]

    /// The spec for `general.architecture`. An unknown name is an error that lists what is supported.
    public static func named(_ name: String) throws -> ArchSpec {
        guard let spec = supported.first(where: { $0.name == name }) else {
            throw ModelError.unsupportedArchitecture(name, supported: supported.map(\.name))
        }
        return spec
    }
}
