// Everything that can go wrong when a GGUF file is turned into a model, as one typed error.
//
// Course: P036 (a weight file is untrusted input: validate every shape before using it) and P035 ("orientation is never
// inferred from equal dimensions"). Three kinds of failure share this enum:
//   config   the metadata does not describe a model this engine can run (missing key, impossible value, unknown architecture)
//   weights  a tensor is missing, has the wrong shape or type, or is one this engine would silently ignore
//   use      a token or a position outside what the model holds
//
// Where llama.cpp falls back to a default or ignores a tensor, this engine refuses (plan section 7.4: "Missing required keys
// are errors, not defaults"). A model that runs with a quietly different configuration produces fluent, wrong text.

public enum ModelError: Error, Equatable, CustomStringConvertible {
    // Config
    case missingKey(String)
    case wrongType(key: String, expected: String)
    case invalidValue(key: String, value: String, reason: String)
    /// `general.architecture` names an architecture this build does not implement.
    case unsupportedArchitecture(String, supported: [String])
    /// The file asks for behavior that changes the output and that this build does not implement (rope scaling, logit scaling).
    case unsupportedFeature(key: String, detail: String)

    // Weights
    case missingTensor(String)
    case wrongTensorShape(name: String, expected: [Int], actual: [Int])
    case wrongTensorType(name: String, expected: String, actual: GGMLType)
    /// The tensor's format has no CPU decoder in this build (Q6_K and Q4_K arrive with M9).
    case unsupportedTensorType(name: String, type: GGMLType)
    /// A tensor the architecture does not use here (a bias, a rope frequency table): ignoring it would compute another model.
    case unexpectedTensor(String)
    /// A norm weight holds a NaN or an infinity. (The big matrices are not scanned: that would read the whole file at load.)
    case nonFiniteValues(tensor: String)
    /// The tokenizer's vocabulary and the embedding matrix disagree about how many tokens there are.
    case vocabularyMismatch(tokenizer: Int, embedding: Int)

    // Use
    case invalidToken(Int, vocabularySize: Int)

    public var description: String {
        switch self {
        case .missingKey(let key):
            return "the file has no '\(key)', which this model needs"
        case .wrongType(let key, let expected):
            return "'\(key)' is not \(expected)"
        case .invalidValue(let key, let value, let reason):
            return "'\(key)' is \(value), which is invalid: \(reason)"
        case .unsupportedArchitecture(let name, let supported):
            return "architecture '\(name)' is not supported (supported: \(supported.joined(separator: ", ")))"
        case .unsupportedFeature(let key, let detail):
            return "the file sets '\(key)' (\(detail)), which this engine does not implement; running without it would give wrong output"
        case .missingTensor(let name):
            return "the file has no tensor '\(name)'"
        case .wrongTensorShape(let name, let expected, let actual):
            return "tensor '\(name)' has dims \(actual), but this model needs \(expected) (first dimension is the contiguous one, plan C1)"
        case .wrongTensorType(let name, let expected, let actual):
            return "tensor '\(name)' is stored as \(actual.name), but this model needs \(expected)"
        case .unsupportedTensorType(let name, let type):
            return "tensor '\(name)' is stored as \(type.name), which this build cannot decode yet"
        case .unexpectedTensor(let name):
            return "the file has a tensor '\(name)' that this model does not use; ignoring it would run a different model"
        case .nonFiniteValues(let tensor):
            return "tensor '\(tensor)' holds a NaN or an infinity"
        case .vocabularyMismatch(let tokenizer, let embedding):
            return "the tokenizer has \(tokenizer) tokens, but the embedding matrix has \(embedding) rows"
        case .invalidToken(let id, let size):
            return "token ID \(id) is outside the vocabulary of \(size) tokens"
        }
    }
}
