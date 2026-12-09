// Test support: llama.cpp's own tokenizer, run as an oracle.
//
// `llama-tokenize` (Homebrew: `brew install llama.cpp`) loads the vocabulary of a GGUF file and prints the token IDs of a
// text. It is the reference for the plan's tokenizer layer ("IDs identical to llama.cpp's"). The binary is only run: it is
// never linked, and nothing of llama.cpp is compiled into this package.
//
// Input and output go through files, not pipes, so a large batch can never deadlock on a full pipe.
//
// Batching. One call costs about 0.15 s, most of it loading the model, so a test sends many texts at once, joined by a
// control token ("<|endoftext|>", which both target models have). llama.cpp cuts the text at control tokens before it
// pre-tokenizes, so the pieces between them are tokenized independently, exactly as if they were sent one by one; the output
// is split at that token's ID. (More than about 8,000 pieces per call gets slow: llama.cpp's special-token pass is quadratic.)

import Foundation
import Testing
@testable import SwiftInfer

enum LlamaTokenize {
    struct Failure: Error, CustomStringConvertible {
        let description: String
    }

    /// The binary, looked for in Homebrew's directories and then on the PATH. nil when llama.cpp is not installed.
    static let executable: URL? = {
        var directories = ["/opt/homebrew/bin", "/usr/local/bin"]
        if let path = ProcessInfo.processInfo.environment["PATH"] { directories += path.split(separator: ":").map(String.init) }
        return directories
            .map { URL(fileURLWithPath: $0).appendingPathComponent("llama-tokenize") }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }()

    static var isAvailable: Bool { executable != nil }

    /// `SWIFTINFER_EXHAUSTIVE=1` switches on the sweeps that take minutes.
    static var exhaustiveRequested: Bool { ProcessInfo.processInfo.environment["SWIFTINFER_EXHAUSTIVE"] == "1" }

    static let hint: Comment = "llama-tokenize is not installed (brew install llama.cpp), so the oracle tests are skipped"
    static let exhaustiveHint: Comment = "the exhaustive sweeps take minutes; run them with SWIFTINFER_EXHAUSTIVE=1"

    /// The IDs `llama-tokenize` prints for exactly these bytes: no escape processing, no BOS.
    static func ids(model: URL, input: [UInt8], parseSpecial: Bool = true) throws -> [Int] {
        guard let executable else { throw Failure(description: "llama-tokenize is not installed") }
        return try TestFiles.withTemporaryDirectory { directory in
            let inputURL = directory.appendingPathComponent("input.txt")
            let outputURL = directory.appendingPathComponent("output.txt")
            try Data(input).write(to: inputURL)
            guard FileManager.default.createFile(atPath: outputURL.path, contents: nil) else {
                throw Failure(description: "cannot create \(outputURL.path)")
            }
            let reader = try FileHandle(forReadingFrom: inputURL)
            let writer = try FileHandle(forWritingTo: outputURL)
            defer { try? reader.close(); try? writer.close() }

            let process = Process()
            process.executableURL = executable
            process.arguments = ["-m", model.path, "--stdin", "--no-escape", "--ids", "--log-disable", "--no-bos"]
                + (parseSpecial ? [] : ["--no-parse-special"])
            process.standardInput = reader
            process.standardOutput = writer
            process.standardError = FileHandle.nullDevice
            try process.run()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else {
                throw Failure(description: "llama-tokenize exited with status \(process.terminationStatus) (\(input.count) input bytes)")
            }
            return try parseList(String(decoding: try Data(contentsOf: outputURL), as: UTF8.self))
        }
    }

    /// "[1, 22, 333]" (with a newline after it) to the numbers; "[]" is the empty list.
    static func parseList(_ output: String) throws -> [Int] {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("["), trimmed.hasSuffix("]") else {
            throw Failure(description: "unexpected llama-tokenize output: \(trimmed.prefix(200))")
        }
        let inner = trimmed.dropFirst().dropLast()
        if inner.allSatisfy(\.isWhitespace) { return [] }
        return try inner.split(separator: ",").map { piece in
            guard let id = Int(piece.trimmingCharacters(in: .whitespaces)) else {
                throw Failure(description: "not a token ID in llama-tokenize output: '\(piece)'")
            }
            return id
        }
    }
}

extension String {
    /// Whether the UTF-8 bytes of `needle` occur in this string's UTF-8 bytes. `String.contains` compares Characters, so it
    /// misses "<|endoftext|>" followed by a combining mark (the ">" and the mark are one Character); a tokenizer cuts bytes.
    func containsBytes(of needle: String) -> Bool { Data(utf8).range(of: Data(needle.utf8)) != nil }
}

/// Texts tokenized by llama.cpp and by this library, side by side.
struct OracleBatch: Sendable {
    static let separator = "<|endoftext|>"

    let modelURL: URL
    let tokenizer: Tokenizer
    let separatorID: Int

    init(_ pinned: PinnedModel) throws {
        modelURL = try #require(ModelFiles.url(for: pinned), ModelFiles.hint(pinned))
        tokenizer = try LoadedTokenizers.tokenizer(pinned)
        separatorID = try #require(tokenizer.vocabulary.id(forText: Self.separator))
    }

    struct Mismatch: Sendable, CustomStringConvertible {
        let text: String
        let oracle: [Int]
        let ours: [Int]

        var description: String {
            let scalars = text.unicodeScalars.map { "U+" + String($0.value, radix: 16, uppercase: true) }.joined(separator: " ")
            return "\(scalars): llama.cpp \(oracle), ours \(ours)"
        }
    }

    /// The units where the two tokenizers disagree. A unit must not contain the separator text (it would be cut in two).
    /// This library's side uses `.skip` for bytes with no token, which is what llama.cpp does.
    func compare(_ units: [String]) throws -> [Mismatch] {
        if let index = units.firstIndex(where: { $0.containsBytes(of: Self.separator) }) {
            throw LlamaTokenize.Failure(description: "text \(index) contains the separator \(Self.separator), so the batch could not be cut apart")
        }
        let joined = units.joined(separator: Self.separator)
        let flat = try LlamaTokenize.ids(model: modelURL, input: Array(joined.utf8))
        var expected: [[Int]] = [[]]
        for id in flat {
            if id == separatorID { expected.append([]) } else { expected[expected.count - 1].append(id) }
        }
        guard expected.count == units.count else {
            throw LlamaTokenize.Failure(description: "llama.cpp gave \(expected.count) pieces for \(units.count) texts")
        }
        var mismatches: [Mismatch] = []
        for (unit, theirs) in zip(units, expected) {
            let ours = try tokenizer.encode(unit, addSpecial: false, parseSpecial: true, missingBytes: .skip)
            if ours != theirs { mismatches.append(Mismatch(text: unit, oracle: theirs, ours: ours)) }
        }
        return mismatches
    }
}

// MARK: Many batches at once

/// Results gathered from the threads of a sweep.
final class SweepResults: @unchecked Sendable {
    private let lock = NSLock()
    private var mismatches: [OracleBatch.Mismatch] = []
    private var failures: [String] = []
    private var units = 0

    func record(units count: Int, mismatches found: [OracleBatch.Mismatch]) {
        lock.lock(); defer { lock.unlock() }
        units += count
        mismatches += found
    }

    func record(failure: String) {
        lock.lock(); defer { lock.unlock() }
        failures.append(failure)
    }

    var snapshot: (units: Int, mismatches: [OracleBatch.Mismatch], failures: [String]) {
        lock.lock(); defer { lock.unlock() }
        return (units, mismatches.sorted { $0.description < $1.description }, failures.sorted())
    }
}

extension OracleBatch {
    /// Compares `count` texts with llama.cpp, `perCall` to a call and many calls at once; `text(i)` makes text number i.
    func compareInParallel(count: Int, perCall: Int = 4_000, text: @Sendable (Int) -> String) -> SweepResults {
        let calls = (count + perCall - 1) / perCall
        let results = SweepResults()
        DispatchQueue.concurrentPerform(iterations: calls) { call in
            let range = (call * perCall)..<min((call + 1) * perCall, count)
            let units = range.map(text)
            do {
                results.record(units: units.count, mismatches: try compare(units))
            } catch {
                results.record(failure: "texts \(range.lowerBound)..<\(range.upperBound): \(error)")
            }
        }
        return results
    }
}
