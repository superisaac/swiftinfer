// Test support for M4: a tiny dense decoder written as a GGUF file, and an independent reference that runs it.
//
// Plan section 5 ("Synthetic: tiny dense and MoE GGUFs written by our own test-support writer: hermetic tests with no downloads")
// and section 8, layers 5 and 6. Two things live here:
//
//   TinyModel            random weights of a chosen shape, encoded in a chosen format (F32, F16, BF16, Q8_0, Q4_0) and written
//                        through `GGUFBuilder`. It keeps the weights *as the file encodes them*, decoded by the test-side
//                        decoders, so the reference sees exactly the numbers the library will read.
//   ReferenceTransformer a full-sequence forward pass in Double. It shares no code with the library: it has no cache and no
//                        steps, it computes every position of the prompt at once with a causal mask, and it writes RoPE as
//                        one formula per element where the library rotates pairs. This is the "full-prefix recompute" oracle
//                        of verification layer 6, and, run over a whole prompt, the model oracle of layer 5.

import Foundation
import Testing
@testable import SwiftInfer

// MARK: A tiny model as a GGUF file

struct TinyModelSpec {
    var blocks = 2
    var embedding = 32
    var heads = 4
    var kvHeads = 2
    var feedForward = 64
    var vocabulary = 40
    var context = 64
    var ropeBase: Float = 10_000
    var epsilon: Float = 1e-5
    /// nil: `rope.dimension_count` is not written, and the whole head rotates.
    var ropeDimensions: Int?
    /// nil: `attention.key_length` is not written, and the head dimension is `embedding / heads`.
    var keyLength: Int?
    var matrixType = GGMLType.f32
    var tiedHead = false
    var seed: UInt64 = 1
    /// Extra metadata keys, for the tests of unsupported features.
    var extraMetadata: [MetadataEntry] = []
    /// Also write the toy tokenizer of the course (266 tokens), so that the file can serve a whole generation.
    var includeToyTokenizer = false
    /// Experts per layer. 0 writes a dense `llama` model; > 0 writes an `olmoe` model with a softmax router, no
    /// renormalization, a whole-vector QK-norm and NEOX RoPE (plan 4.4 and 7.7). `expertsUsed` is the top-k.
    var experts = 0
    var expertsUsed = 0
    /// One expert's feed-forward width. nil: the dense `feedForward` width.
    var expertFeedForward: Int?
    /// Write the QK-norm tensors. Implied by `experts > 0`.
    var qkNorm = false

    var architecture: String { experts > 0 ? "olmoe" : "llama" }
    var expertWidth: Int { expertFeedForward ?? feedForward }
    var hasQKNorm: Bool { qkNorm || experts > 0 }

    var headDimension: Int { keyLength ?? embedding / heads }
    var queryWidth: Int { heads * headDimension }
    var keyValueWidth: Int { kvHeads * headDimension }
}

/// One tensor as the file stores it, decoded to Double by the test-side decoders.
struct ReferenceTensor {
    /// As stored: `dims[0]` is the contiguous dimension, the number of columns.
    let dims: [Int]
    /// Row-major: `rows` rows of `columns` values.
    let values: [Double]

    var columns: Int { dims[0] }
    var rows: Int { values.count / dims[0] }

    func row(_ index: Int) -> ArraySlice<Double> { values[index * columns ..< (index + 1) * columns] }
}

struct TinyModel {
    let spec: TinyModelSpec
    let builder: GGUFBuilder
    /// Every tensor by its GGUF name, as decoded from the bytes written to the file.
    let tensors: [String: ReferenceTensor]

    init(_ spec: TinyModelSpec) {
        self.spec = spec
        var random = SplitMix64(seed: spec.seed)
        var specs: [TensorSpec] = []
        var decoded: [String: ReferenceTensor] = [:]

        func add(_ name: String, dims: [Int], type: GGMLType, scale: Double, around one: Bool = false) {
            let count = dims.reduce(1, *)
            var values = random.gaussianVector(count: count, scale: scale)
            if one { values = values.map { 1 + $0 } }
            var tensor = TensorSpec(name, dims: dims.map { UInt64($0) }, type: type)
            switch type {
            case .f32:
                tensor.data = QuantReference.f32Bytes(values)
                decoded[name] = ReferenceTensor(dims: dims, values: values.map(Double.init))
            case .f16:
                tensor.data = QuantReference.f16Bytes(values)
                decoded[name] = ReferenceTensor(dims: dims, values: values.map { Double(Float16($0)) })
            case .q8_0:
                let encoded = QuantReference.encodeQ8_0(values)
                tensor.data = encoded.bytes
                decoded[name] = ReferenceTensor(dims: dims, values: QuantReference.decodeQ8_0(encoded.bytes))
            case .q4_0:
                let encoded = QuantReference.encodeQ4_0(values)
                tensor.data = encoded.bytes
                decoded[name] = ReferenceTensor(dims: dims, values: QuantReference.decodeQ4_0(encoded.bytes))
            default:
                preconditionFailure("TinyModel does not write \(type.name)")
            }
            specs.append(tensor)
        }
        /// A weight matrix: values of size about 1/sqrt(columns), so activations stay around 1 through every layer.
        func matrix(_ name: String, columns: Int, rows: Int) {
            add(name, dims: [columns, rows], type: spec.matrixType, scale: 1 / Double(columns).squareRoot())
        }
        func norm(_ name: String, count: Int) {
            add(name, dims: [count], type: .f32, scale: 0.1, around: true)
        }

        add("token_embd.weight", dims: [spec.embedding, spec.vocabulary], type: spec.matrixType, scale: 0.5)
        norm("output_norm.weight", count: spec.embedding)
        if !spec.tiedHead { add("output.weight", dims: [spec.embedding, spec.vocabulary], type: spec.matrixType, scale: 0.5) }
        for block in 0..<spec.blocks {
            let prefix = "blk.\(block)."
            norm(prefix + "attn_norm.weight", count: spec.embedding)
            matrix(prefix + "attn_q.weight", columns: spec.embedding, rows: spec.queryWidth)
            matrix(prefix + "attn_k.weight", columns: spec.embedding, rows: spec.keyValueWidth)
            matrix(prefix + "attn_v.weight", columns: spec.embedding, rows: spec.keyValueWidth)
            matrix(prefix + "attn_output.weight", columns: spec.queryWidth, rows: spec.embedding)
            if spec.hasQKNorm {
                norm(prefix + "attn_q_norm.weight", count: spec.queryWidth)
                norm(prefix + "attn_k_norm.weight", count: spec.keyValueWidth)
            }
            norm(prefix + "ffn_norm.weight", count: spec.embedding)
            if spec.experts > 0 {
                // The router is F32 (Appendix B), the expert tensors are 3-D with the expert as the last dimension (C2).
                add(prefix + "ffn_gate_inp.weight", dims: [spec.embedding, spec.experts], type: .f32, scale: 0.5)
                add(prefix + "ffn_gate_exps.weight", dims: [spec.embedding, spec.expertWidth, spec.experts],
                    type: spec.matrixType, scale: 1 / Double(spec.embedding).squareRoot())
                add(prefix + "ffn_up_exps.weight", dims: [spec.embedding, spec.expertWidth, spec.experts],
                    type: spec.matrixType, scale: 1 / Double(spec.embedding).squareRoot())
                add(prefix + "ffn_down_exps.weight", dims: [spec.expertWidth, spec.embedding, spec.experts],
                    type: spec.matrixType, scale: 1 / Double(spec.expertWidth).squareRoot())
            } else {
                matrix(prefix + "ffn_gate.weight", columns: spec.embedding, rows: spec.feedForward)
                matrix(prefix + "ffn_up.weight", columns: spec.embedding, rows: spec.feedForward)
                matrix(prefix + "ffn_down.weight", columns: spec.feedForward, rows: spec.embedding)
            }
        }

        let arch = spec.architecture
        var metadata: [MetadataEntry] = [
            .value("general.architecture", .string(arch)),
            .value("\(arch).block_count", .uint32(UInt32(spec.blocks))),
            .value("\(arch).context_length", .uint32(UInt32(spec.context))),
            .value("\(arch).embedding_length", .uint32(UInt32(spec.embedding))),
            .value("\(arch).feed_forward_length", .uint32(UInt32(spec.feedForward))),
            .value("\(arch).attention.head_count", .uint32(UInt32(spec.heads))),
            .value("\(arch).attention.head_count_kv", .uint32(UInt32(spec.kvHeads))),
            .value("\(arch).attention.layer_norm_rms_epsilon", .float32(spec.epsilon)),
            .value("\(arch).rope.freq_base", .float32(spec.ropeBase)),
        ]
        if let ropeDimensions = spec.ropeDimensions {
            metadata.append(.value("\(arch).rope.dimension_count", .uint32(UInt32(ropeDimensions))))
        }
        if let keyLength = spec.keyLength {
            metadata.append(.value("\(arch).attention.key_length", .uint32(UInt32(keyLength))))
        }
        if spec.experts > 0 {
            metadata.append(.value("\(arch).expert_count", .uint32(UInt32(spec.experts))))
            metadata.append(.value("\(arch).expert_used_count", .uint32(UInt32(spec.expertsUsed))))
            if spec.expertFeedForward != nil {
                metadata.append(.value("\(arch).expert_feed_forward_length", .uint32(UInt32(spec.expertWidth))))
            }
        }
        metadata += spec.extraMetadata
        if spec.includeToyTokenizer {
            metadata += ToyTokenizer.metadata().filter { $0.keyName != "general.architecture" }
        }

        var builder = GGUFBuilder()
        builder.metadata = metadata
        builder.tensors = specs
        self.builder = builder
        tensors = decoded
    }

    /// The model as a parsed file (the mapping outlives the temporary file that held it).
    func file() throws -> GGUFFile { try TestFiles.parse(builder.build().bytes) }

    func weights() throws -> ModelWeights { try ModelWeights(file: try file()) }

    /// The same configuration, for the reference.
    var reference: ReferenceTransformer {
        ReferenceTransformer(
            blocks: spec.blocks, embedding: spec.embedding, heads: spec.heads, kvHeads: spec.kvHeads,
            headDimension: spec.headDimension, rotatedFeatures: spec.ropeDimensions ?? spec.headDimension,
            ropeBase: Double(spec.ropeBase), epsilon: Double(spec.epsilon),
            pairing: spec.experts > 0 ? .halves : .adjacent,
            experts: spec.experts, expertsUsed: spec.expertsUsed, expertFeedForward: spec.expertWidth,
            qkNorm: spec.hasQKNorm, weights: DecodedWeights(tensors: tensors))
    }
}

// MARK: The independent reference

/// The weights as the reference reads them: by name, as Doubles. There are two sources. `DecodedWeights` holds every tensor of a
/// tiny model, decoded by the test-side decoders, so its products are exact Double sums. `FileWeights` reads a real model
/// through the library's row decoding and its GEMV: a real model is too big to decode in a test, and those two pieces have their
/// own independent tests (the formats and the GEMV against the test-side decoders), so what is left to check at the scale of a
/// real model is how the model is wired together, and the reference borrows none of that.
protocol ReferenceWeights {
    func has(_ name: String) -> Bool
    /// One row of a matrix: a token's embedding.
    func row(_ name: String, _ index: Int) -> [Double]
    /// A norm weight.
    func vector(_ name: String) -> [Double]
    /// `matrix · v` for every `v` of `vectors`.
    func multiply(_ name: String, _ vectors: [[Double]]) -> [[Double]]
    /// `rows` rows of `matrix` starting at `rowOffset` times each vector. An expert's slab of a 3-D tensor (plan C2).
    func multiply(_ name: String, _ vectors: [[Double]], rowOffset: Int, rows: Int) -> [[Double]]
}

struct DecodedWeights: ReferenceWeights {
    let tensors: [String: ReferenceTensor]

    func has(_ name: String) -> Bool { tensors[name] != nil }
    func row(_ name: String, _ index: Int) -> [Double] { Array(tensors[name]!.row(index)) }
    func vector(_ name: String) -> [Double] { tensors[name]!.values }

    func multiply(_ name: String, _ vectors: [[Double]]) -> [[Double]] {
        let matrix = tensors[name]!
        return multiply(name, vectors, rowOffset: 0, rows: matrix.rows)
    }

    func multiply(_ name: String, _ vectors: [[Double]], rowOffset: Int, rows: Int) -> [[Double]] {
        let matrix = tensors[name]!
        return vectors.map { vector in
            (0..<rows).map { row in
                var total = 0.0
                for column in 0..<matrix.columns { total += matrix.values[(rowOffset + row) * matrix.columns + column] * vector[column] }
                return total
            }
        }
    }
}

/// A model file read through the library's own decoding. (A failure to read a file that has already parsed is a test bug, and
/// ends the run.)
struct FileWeights: ReferenceWeights {
    let file: GGUFFile

    func has(_ name: String) -> Bool { file.tensor(named: name) != nil }
    func row(_ name: String, _ index: Int) -> [Double] {
        try! file.dequantizeRow(index, of: file.tensor(named: name)!).map(Double.init)
    }
    func vector(_ name: String) -> [Double] { row(name, 0) }

    func multiply(_ name: String, _ vectors: [[Double]]) -> [[Double]] {
        // The library's GEMV is optimized and row-parallel; the test target is not compiled with -O, so the whole-matrix case
        // must use it or a 49,152-row output head takes minutes (found when the slab method was added for M7).
        let tensor = file.tensor(named: name)!
        return vectors.map { try! cpuGEMV(tensor, in: file, x: $0.map(Float.init)).map(Double.init) }
    }

    func multiply(_ name: String, _ vectors: [[Double]], rowOffset: Int, rows: Int) -> [[Double]] {
        let tensor = file.tensor(named: name)!
        if rowOffset == 0 && rows == tensor.rows { return multiply(name, vectors) }
        return vectors.map { vector in
            (0..<rows).map { try! Double(file.dot(row: rowOffset + $0, of: tensor, with: vector.map(Float.init))) }
        }
    }
}

struct ReferenceTransformer {
    /// Which two features of a head share a rotation angle. Named for what they are, not after the library's `RopeStyle`.
    enum Pairing {
        /// Features 2i and 2i + 1.
        case adjacent
        /// Features i and i + n/2, where n is the number of rotated features.
        case halves
    }

    let blocks: Int
    let embedding: Int
    let heads: Int
    let kvHeads: Int
    let headDimension: Int
    /// The three settings below are `var` so that a test can change one and show that the comparison notices it.
    var rotatedFeatures: Int
    var ropeBase: Double
    var epsilon: Double
    var pairing: Pairing
    /// 0: dense. > 0: a softmax router and `expertsUsed` expert FFNs of `expertFeedForward` hidden features (plan 4.4).
    var experts: Int = 0
    var expertsUsed: Int = 0
    var expertFeedForward: Int = 0
    /// Whole-vector QK-norm before RoPE (plan C7).
    var qkNorm: Bool = false
    let weights: any ReferenceWeights

    /// The logits at every position of `tokens`: the whole prompt in one pass, with a causal mask and no cache.
    func logits(tokens: [Int]) -> [[Double]] {
        let length = tokens.count
        var residual: [[Double]] = tokens.map { weights.row("token_embd.weight", $0) }

        for block in 0..<blocks {
            let prefix = "blk.\(block)."
            // Attention
            let attentionNorm = weights.vector(prefix + "attn_norm.weight")
            let normed = residual.map { rmsNorm($0, attentionNorm) }
            var queries = weights.multiply(prefix + "attn_q.weight", normed)
            var keys = weights.multiply(prefix + "attn_k.weight", normed)
            let values = weights.multiply(prefix + "attn_v.weight", normed)
            if qkNorm {
                let queryNorm = weights.vector(prefix + "attn_q_norm.weight")
                let keyNorm = weights.vector(prefix + "attn_k_norm.weight")
                queries = queries.map { rmsNorm($0, queryNorm) }
                keys = keys.map { rmsNorm($0, keyNorm) }
            }
            for position in 0..<length {
                rotate(&queries[position], heads: heads, position: position)
                rotate(&keys[position], heads: kvHeads, position: position)
            }
            var attended = [[Double]](repeating: [Double](repeating: 0, count: heads * headDimension), count: length)
            for position in 0..<length {
                for head in 0..<heads {
                    // Query head `head` reads key/value head floor(head * kvHeads / heads): the same as head / (heads / kvHeads).
                    let shared = head * kvHeads / heads
                    var scores = [Double](repeating: 0, count: position + 1)
                    for earlier in 0...position {
                        var dot = 0.0
                        for feature in 0..<headDimension {
                            dot += queries[position][head * headDimension + feature] * keys[earlier][shared * headDimension + feature]
                        }
                        scores[earlier] = dot / Double(headDimension).squareRoot()
                    }
                    let probabilities = softmax(scores)
                    for feature in 0..<headDimension {
                        var total = 0.0
                        for earlier in 0...position { total += probabilities[earlier] * values[earlier][shared * headDimension + feature] }
                        attended[position][head * headDimension + feature] = total
                    }
                }
            }
            let projected = weights.multiply(prefix + "attn_output.weight", attended)
            residual = zip(residual, projected).map { zip($0, $1).map(+) }

            // Feed-forward
            let feedForwardNorm = weights.vector(prefix + "ffn_norm.weight")
            let normedAgain = residual.map { rmsNorm($0, feedForwardNorm) }
            if experts == 0 {
                let gate = weights.multiply(prefix + "ffn_gate.weight", normedAgain)
                let up = weights.multiply(prefix + "ffn_up.weight", normedAgain)
                let hidden = zip(gate, up).map { pair in zip(pair.0, pair.1).map { g, u in g / (1 + exp(-g)) * u } }
                let down = weights.multiply(prefix + "ffn_down.weight", hidden)
                residual = zip(residual, down).map { zip($0, $1).map(+) }
            } else {
                // The same recipe as the library's cpuMixtureOfExperts, written independently in Double: softmax over every
                // expert, top-k by (probability, id), each expert's silu(gate x) * (up x) through its slab, no renormalization.
                residual = (0..<length).map { position in
                    let x = normedAgain[position]
                    let router = weights.multiply(prefix + "ffn_gate_inp.weight", [x])[0]
                    let probabilities = softmax(router)
                    let order = probabilities.indices.sorted {
                        probabilities[$0] == probabilities[$1] ? $0 < $1 : probabilities[$0] > probabilities[$1]
                    }
                    var output = [Double](repeating: 0, count: embedding)
                    for expert in order.prefix(expertsUsed) {
                        let gate = weights.multiply(prefix + "ffn_gate_exps.weight", [x],
                                                    rowOffset: expert * expertFeedForward, rows: expertFeedForward)[0]
                        let up = weights.multiply(prefix + "ffn_up_exps.weight", [x],
                                                  rowOffset: expert * expertFeedForward, rows: expertFeedForward)[0]
                        let hidden = zip(gate, up).map { g, u in g / (1 + exp(-g)) * u }
                        let down = weights.multiply(prefix + "ffn_down_exps.weight", [hidden],
                                                    rowOffset: expert * embedding, rows: embedding)[0]
                        for feature in 0..<embedding { output[feature] += probabilities[expert] * down[feature] }
                    }
                    return zip(residual[position], output).map(+)
                }
            }
        }

        let outputNorm = weights.vector("output_norm.weight")
        let finalNormed = residual.map { rmsNorm($0, outputNorm) }
        // A tied head reuses the embedding.
        return weights.multiply(weights.has("output.weight") ? "output.weight" : "token_embd.weight", finalNormed)
    }

    // MARK: Pieces

    private func rmsNorm(_ x: [Double], _ weight: [Double]) -> [Double] {
        let meanSquare = x.map { $0 * $0 }.reduce(0, +) / Double(x.count)
        let factor = 1 / (meanSquare + epsilon).squareRoot()
        return zip(x, weight).map { $0 * factor * $1 }
    }

    private func softmax(_ x: [Double]) -> [Double] {
        let top = x.max()!
        let exponentials = x.map { exp($0 - top) }
        let total = exponentials.reduce(0, +)
        return exponentials.map { $0 / total }
    }

    /// RoPE as one formula per feature. A rotated feature `d` has a partner and a pair index `i`; with `a` the first feature
    /// of the pair and `b` the second, the new `a` is `a cos - b sin` and the new `b` is `a sin + b cos`.
    private func rotate(_ x: inout [Double], heads: Int, position: Int) {
        let original = x
        for head in 0..<heads {
            for feature in 0..<rotatedFeatures {
                let isFirst: Bool, pair: Int, partner: Int
                switch pairing {
                case .adjacent:
                    isFirst = feature % 2 == 0
                    pair = feature / 2
                    partner = isFirst ? feature + 1 : feature - 1
                case .halves:
                    isFirst = feature < rotatedFeatures / 2
                    pair = isFirst ? feature : feature - rotatedFeatures / 2
                    partner = isFirst ? feature + rotatedFeatures / 2 : feature - rotatedFeatures / 2
                }
                let angle = Double(position) * exp(-2 * Double(pair) / Double(rotatedFeatures) * log(ropeBase))
                let own = original[head * headDimension + feature]
                let other = original[head * headDimension + partner]
                x[head * headDimension + feature] = isFirst
                    ? own * cos(angle) - other * sin(angle)
                    : other * sin(angle) + own * cos(angle)
            }
        }
    }
}

// MARK: Editing a model file, and reading errors

extension TinyModel {
    /// The model as a parsed file after `edit` changed what the builder would write: a metadata key, a tensor's shape or type.
    func file(edit: (inout GGUFBuilder) -> Void) throws -> GGUFFile {
        var edited = builder
        edit(&edited)
        return try TestFiles.parse(edited.build().bytes)
    }
}

extension GGUFBuilder {
    mutating func removeMetadata(_ keys: String...) {
        metadata.removeAll { keys.contains($0.keyName) }
    }

    /// Replaces the key's value, or adds the key. (A repeated key would be a parse error.)
    mutating func setMetadata(_ key: String, _ value: GGUFValue) {
        metadata.removeAll { $0.keyName == key }
        metadata.append(.value(key, value))
    }

    /// Edits the tensor with this name. A missing name is a test bug.
    mutating func editTensor(_ name: String, _ edit: (inout TensorSpec) -> Void) {
        guard let index = tensors.firstIndex(where: { $0.name == name }) else {
            preconditionFailure("the model has no tensor '\(name)'")
        }
        edit(&tensors[index])
    }

    mutating func removeTensor(_ name: String) {
        tensors.removeAll { $0.name == name }
    }
}

extension ModelError {
    /// The case without its payload. The switch is exhaustive on purpose: adding a case stops the tests compiling until they
    /// are taught about it.
    var caseName: String {
        switch self {
        case .missingKey: return "missingKey"
        case .wrongType: return "wrongType"
        case .invalidValue: return "invalidValue"
        case .unsupportedArchitecture: return "unsupportedArchitecture"
        case .unsupportedFeature: return "unsupportedFeature"
        case .missingTensor: return "missingTensor"
        case .wrongTensorShape: return "wrongTensorShape"
        case .wrongTensorType: return "wrongTensorType"
        case .unsupportedTensorType: return "unsupportedTensorType"
        case .unexpectedTensor: return "unexpectedTensor"
        case .nonFiniteValues: return "nonFiniteValues"
        case .vocabularyMismatch: return "vocabularyMismatch"
        case .invalidToken: return "invalidToken"
        }
    }

    /// The metadata key or the tensor name the error is about, where it has one.
    var subject: String? {
        switch self {
        case .missingKey(let key), .wrongType(let key, _), .invalidValue(let key, _, _), .unsupportedFeature(let key, _):
            return key
        case .missingTensor(let name), .wrongTensorShape(let name, _, _), .wrongTensorType(let name, _, _),
             .unsupportedTensorType(let name, _), .unexpectedTensor(let name), .nonFiniteValues(let name):
            return name
        case .unsupportedArchitecture, .vocabularyMismatch, .invalidToken:
            return nil
        }
    }
}

/// `body` loads something that is wrong: it must fail with a `ModelError` of case `kind`, about `subject` (a metadata key or a
/// tensor name). Succeeding, or failing with another kind of error, is a test failure.
func expectModelError(
    _ kind: String, _ subject: String?, sourceLocation: SourceLocation = #_sourceLocation, _ body: () throws -> Void
) {
    do {
        try body()
        Issue.record("it was accepted, but it should be refused as \(kind) about \(subject ?? "nothing")", sourceLocation: sourceLocation)
    } catch let error as ModelError {
        #expect(
            error.caseName == kind && error.subject == subject,
            "refused as '\(error)', expected \(kind) about \(subject ?? "nothing")", sourceLocation: sourceLocation)
    } catch {
        Issue.record("expected a ModelError, got \(error)", sourceLocation: sourceLocation)
    }
}

/// The index of the largest value, and the smallest index among equal values: the greedy rule of the sampler.
func argmax<T: Comparable>(_ values: [T]) -> Int {
    var best = 0
    for index in values.indices.dropFirst() where values[index] > values[best] { best = index }
    return best
}
