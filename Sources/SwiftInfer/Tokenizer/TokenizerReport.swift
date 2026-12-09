// `swiftinfer tokenize`: what the tokenizer does to a text, token by token, and what a model's tokenizer contains.
//
// The `--ids` form prints exactly what `llama-tokenize --ids` prints ("[12092, 13, 1533, 2]"), so the two tools can be
// compared with a diff. That is how the golden vectors of the tests were produced and checked.

import Foundation

public struct TokenizeOptions: Sendable {
    /// Print only the ID list, in llama-tokenize's format.
    public var idsOnly = false
    /// Recognize control tokens' texts in the input (see `Tokenizer.encode`).
    public var parseSpecial = true
    /// Add the BOS and EOS tokens if the model's file asks for them.
    public var addSpecial = true
    /// Drop bytes the vocabulary has no token for (llama.cpp's behavior) instead of failing.
    public var skipMissingBytes = false

    public init() {}
}

/// The text of the `tokenize` command: the token IDs of `text`, one per line with what each token is and writes.
public func tokenizeReport(path: String, text: String, options: TokenizeOptions) throws -> String {
    let tokenizer = try Tokenizer(file: try GGUFFile(path: path))
    let ids = try tokenizer.encode(
        text, addSpecial: options.addSpecial, parseSpecial: options.parseSpecial,
        missingBytes: options.skipMissingBytes ? .skip : .error)
    if options.idsOnly { return "[" + ids.map(String.init).joined(separator: ", ") + "]\n" }

    var lines = ["      ID  TYPE          TOKEN TEXT                WRITES"]
    for id in ids {
        let type = tokenizer.vocabulary.types[id]
        let written = try tokenizer.decodeBytes([id], renderSpecial: true)
        // A normal token's text is made of byte stand-ins, which are visible ("Ġ" for a space). The text of a control or
        // user-defined token is plain text, so it is quoted: otherwise a run of spaces would look like an empty column.
        let text = tokenizer.vocabulary.texts[id]
        let shown = type == .normal ? printable(text, limit: 24) : quoted(Array(text.utf8))
        lines.append(
            pad(String(id), 8, left: true) + "  " + pad(typeName(type), 12) + "  " + pad(shown, 24) + "  " + quoted(written))
    }
    let byteCount = text.utf8.count
    lines.append("")
    lines.append("\(ids.count) token\(ids.count == 1 ? "" : "s") from \(byteCount) byte\(byteCount == 1 ? "" : "s")")
    return lines.joined(separator: "\n") + "\n"
}

/// The text of `tokenize --info`: the tokenizer of a model file, including every token that is matched in the text.
public func tokenizerInfoReport(path: String) throws -> String {
    let tokenizer = try Tokenizer(file: try GGUFFile(path: path))
    let vocabulary = tokenizer.vocabulary
    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append("  " + pad(label, 22) + value) }

    lines.append("Tokenizer of \(path)")
    row("pre-tokenizer", "\(tokenizer.preTokenizer.ggufName)  (" + stageDescription(tokenizer.preTokenizer.stages) + ")")
    let unicode = PreTokenizer.unicodeVersion
    row("letters and numbers", "from Swift's Unicode data, version \(unicode.major).\(unicode.minor)")
    row("vocabulary", "\(groupedDigits(vocabulary.count)) tokens")
    row("merges", "\(groupedDigits(tokenizer.mergeCount)) distinct pairs")
    var histogram: [TokenType: Int] = [:]
    for type in vocabulary.types { histogram[type, default: 0] += 1 }
    row("token types", histogram.keys.sorted { $0.rawValue < $1.rawValue }
        .map { "\(typeName($0)) \(groupedDigits(histogram[$0]!))" }.joined(separator: ", "))
    func tokenDescription(_ id: Int?) -> String { id.map { "\($0) '\(printable(vocabulary.texts[$0]))'" } ?? "none" }
    row("BOS / EOS token", "\(tokenDescription(vocabulary.bosID)) / \(tokenDescription(vocabulary.eosID))")
    row("adds BOS / EOS", "\(vocabulary.addBOS ? "yes" : "no") / \(vocabulary.addEOS ? "yes" : "no")")
    let missing = (0..<256).filter { vocabulary.id(forBytes: ByteUnicodeMap.utf8ForByte[$0]) == nil }
    row("byte characters", "\(256 - missing.count) of 256 have a token"
        + (missing.isEmpty ? "" : "; missing bytes: " + missing.map { String(format: "0x%02X", $0) }.joined(separator: " ")))

    let searched = tokenizer.specialTokenIDs
    lines.append("")
    lines.append("Tokens matched in the text, longest first (\(searched.count)). Control and unknown ones only when special tokens are parsed; user-defined ones always.")
    lines.append("      ID  TYPE          TEXT")
    for id in searched {
        lines.append(pad(String(id), 8, left: true) + "  " + pad(typeName(vocabulary.types[id]), 12) + "  " + "\"" + printable(vocabulary.texts[id]) + "\"")
    }
    return lines.joined(separator: "\n") + "\n"
}

// MARK: Helpers

private func stageDescription(_ stages: [PreTokenizer.Stage]) -> String {
    stages.map { $0 == .isolateNumbers ? "each number alone" : "GPT-2 expression" }.joined(separator: ", then ")
}

private func typeName(_ type: TokenType) -> String {
    switch type {
    case .undefined: return "undefined"
    case .normal: return "normal"
    case .unknown: return "unknown"
    case .control: return "control"
    case .userDefined: return "user-defined"
    case .unused: return "unused"
    case .byte: return "byte"
    }
}

private func pad(_ text: String, _ width: Int, left: Bool = false) -> String {
    let gap = max(0, width - text.count)
    return left ? String(repeating: " ", count: gap) + text : text + String(repeating: " ", count: gap)
}

/// What a token writes, readable: text in double quotes with escapes, or hex for bytes that are not UTF-8 by themselves
/// (a token can hold part of a character).
private func quoted(_ bytes: [UInt8]) -> String {
    guard let text = String(validating: bytes, as: UTF8.self) else {
        return "<" + bytes.map { String(format: "0x%02X", $0) }.joined(separator: " ") + ">"
    }
    var result = "\""
    for scalar in text.unicodeScalars {
        switch scalar {
        case "\n": result += "\\n"
        case "\t": result += "\\t"
        case "\r": result += "\\r"
        case "\"": result += "\\\""
        case "\\": result += "\\\\"
        default:
            if scalar.value < 0x20 || (0x7F...0x9F).contains(scalar.value) {
                result += "\\u{" + String(scalar.value, radix: 16, uppercase: true) + "}"
            } else {
                result.unicodeScalars.append(scalar)
            }
        }
    }
    return result + "\""
}
