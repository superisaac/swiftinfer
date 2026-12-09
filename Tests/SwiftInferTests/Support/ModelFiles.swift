// Test support: finding the pinned model files (plan Appendix A) on this machine.
//
// Policy (plan section 8): weights are never in git. A test that needs a real file is *skipped with a visible message*
// when the file is absent, and never silently passed. `scripts/fetch-models.sh` puts the files where this looks.

import Foundation
import Testing

enum PinnedModel: CaseIterable, Sendable {
    case smolLM2Q8
    case olmoeQ8
    case olmoeQ4

    var fileName: String {
        switch self {
        case .smolLM2Q8: return "SmolLM2-135M-Instruct-Q8_0.gguf"
        case .olmoeQ8: return "olmoe-1b-7b-0924-instruct-q8_0.gguf"
        case .olmoeQ4: return "olmoe-1b-7b-0924-instruct-q4_0.gguf"
        }
    }

    /// The size of the real file, which a header-only sparse copy also has.
    var fileSize: Int {
        switch self {
        case .smolLM2Q8: return 144_811_360
        case .olmoeQ8: return 7_359_943_136
        case .olmoeQ4: return 3_928_037_856
        }
    }
}

enum ModelFiles {
    /// `$SWIFTINFER_MODELS`, or `models/` at the repository root (found from this file's own path).
    static var directory: URL {
        if let override = ProcessInfo.processInfo.environment["SWIFTINFER_MODELS"], !override.isEmpty {
            return URL(fileURLWithPath: override, isDirectory: true)
        }
        // Tests/SwiftInferTests/Support/ModelFiles.swift -> four levels up is the repository root.
        var url = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 { url.deleteLastPathComponent() }
        return url.appendingPathComponent("models", isDirectory: true)
    }

    /// The full file if it is there, else the header-only copy. nil if neither exists.
    static func url(for model: PinnedModel) -> URL? {
        let candidates = [
            directory.appendingPathComponent(model.fileName),
            directory.appendingPathComponent("headers").appendingPathComponent(model.fileName),
        ]
        return candidates.first { FileManager.default.fileExists(atPath: $0.path) }
    }

    static func isAvailable(_ model: PinnedModel) -> Bool { url(for: model) != nil }

    /// The complete file, never a header-only copy: a file of the pinned size directly in the models directory.
    /// (A header copy has the true size too, but it lives in `headers/` and is mostly holes.)
    static func fullURL(for model: PinnedModel) -> URL? {
        let url = directory.appendingPathComponent(model.fileName)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? nil
        return size == model.fileSize ? url : nil
    }

    static func isFull(_ model: PinnedModel) -> Bool { fullURL(for: model) != nil }

    /// Message for `.enabled(if:)`: says how to get the file.
    static func hint(_ model: PinnedModel) -> Comment {
        "\(model.fileName) is not in \(directory.path); run scripts/fetch-models.sh (headers or get)"
    }

    static func fullHint(_ model: PinnedModel) -> Comment {
        "the complete \(model.fileName) is not in \(directory.path); run scripts/fetch-models.sh get"
    }
}
