// ArchSpec: the few places where architectures that share the decoder skeleton differ.
//
// Course: P035 (the block is the same for every dense decoder), P015 (RoPE). Plan decision D9: a new architecture is one small
// struct of flags and one golden test, not new control flow.
//
// M4 knows one architecture, `llama`. M7 adds `olmoe` and with it the fields it needs (QK-norm kind, MoE gating and
// renormalization); a field is added when the code that reads it exists and is tested, not before.

/// How RoPE pairs the features of one head (plan C6). The two styles rotate the same angles, so they differ only in which
/// two features share an angle, and a model trained with one gives garbage with the other.
public enum RopeStyle: String, Equatable, Sendable {
    /// Adjacent pairs `(2i, 2i + 1)`: llama.cpp's `NORM`, used by `llama` (the converter permutes Q and K rows to match).
    case norm
    /// Pairs offset by half the rotary width `(i, i + n/2)`: llama.cpp's `NEOX`, used by `olmoe`, `qwen2`, `qwen3`.
    case neox
}

public struct ArchSpec: Equatable, Sendable {
    /// The value of `general.architecture`, and the prefix of every hyperparameter key (`llama.block_count`).
    public let name: String
    public let ropeStyle: RopeStyle

    public static let llama = ArchSpec(name: "llama", ropeStyle: .norm)

    /// Every architecture this build can run.
    public static let supported: [ArchSpec] = [.llama]

    /// The spec for `general.architecture`. An unknown name is an error that lists what is supported.
    public static func named(_ name: String) throws -> ArchSpec {
        guard let spec = supported.first(where: { $0.name == name }) else {
            throw ModelError.unsupportedArchitecture(name, supported: supported.map(\.name))
        }
        return spec
    }
}
