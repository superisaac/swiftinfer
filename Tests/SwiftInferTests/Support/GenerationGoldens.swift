// Test support for M4: the golden generations that llama.cpp produced (Fixtures/generation-goldens.json), decoded.
//
// The file is written by scripts/gen-generation-goldens.py. For each prompt it holds the prompt IDs, the greedy continuation
// with the five most likely tokens (and their log-probabilities) at every step, and, where llama.cpp's debug tool could be
// used, the ten largest raw logits at the last prompt position. It also holds `selfDifference`: how far llama.cpp's own
// other configurations (F16 cache, Metal) are from the reference configuration. That is the noise floor of any comparison
// with llama.cpp, and the tolerances of the tests are set against it (plan section 4.1b, risk R3).

import Foundation

struct GenerationGoldens: Decodable {
    struct Oracle: Decodable {
        let tool: String
        let build: String
        let referenceConfiguration: String
        let generated: String
        let note: String
    }

    struct Candidate: Decodable {
        let id: Int
        let logprob: Double
    }

    struct RawLogit: Decodable {
        let id: Int
        let logit: Double
    }

    struct Step: Decodable {
        /// The token llama.cpp chose (greedy: the most likely).
        let id: Int
        /// The five most likely tokens, best first.
        let top: [Candidate]
    }

    struct Continuation: Decodable {
        /// The generated tokens. The end-of-sequence token that ends a generation is not among them.
        let ids: [Int]
        /// "length" or "eos".
        let finish: String
        /// One entry per sampled token, the final EOS included, so `steps.count == ids.count + 1` for a generation that ended.
        let steps: [Step]
    }

    struct Difference: Decodable {
        let max: Double
        let mean: Double
    }

    struct SelfDifference: Decodable {
        let cacheF16: Difference
        let metal: Difference
    }

    struct Prompt: Decodable {
        let name: String
        let text: String
        let promptIDs: [Int]
        let continuation: Continuation
        /// The ten largest logits at the last prompt position, nil where llama.cpp's debug tool cannot take the prompt.
        let lastPositionTop: [RawLogit]?
        let selfDifference: SelfDifference?
    }

    struct Model: Decodable {
        let file: String
        let steps: Int
        let prompts: [Prompt]
    }

    let oracle: Oracle
    let models: [String: Model]

    /// Tests/SwiftInferTests/Fixtures/generation-goldens.json, found from this file's own path.
    static let fileURL: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Fixtures").appendingPathComponent("generation-goldens.json")

    static func load() throws -> GenerationGoldens {
        try JSONDecoder().decode(GenerationGoldens.self, from: Data(contentsOf: fileURL))
    }
}
