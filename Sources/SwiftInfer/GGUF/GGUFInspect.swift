// The text behind `swiftinfer inspect FILE`: what a GGUF file says about itself, without loading any weights.
//
// Every figure in plan section 4.2 was first read from a file header by a throwaway script. This is that script,
// kept as a supported command, so the evidence can be re-checked on any model.
//
// A model file is untrusted input (P036), and this report prints its strings. Names and metadata text are shown
// through `printable`, which escapes control characters, so a hostile `general.name` cannot send terminal escape
// sequences to whoever runs `inspect`.

import Foundation

public struct InspectOptions: Sendable {
    /// List every tensor with its offsets instead of the grouped table.
    public var listAllTensors: Bool
    /// List every metadata key with a one-line summary of its value.
    public var listMetadata: Bool

    public init(listAllTensors: Bool = false, listMetadata: Bool = false) {
        self.listAllTensors = listAllTensors
        self.listMetadata = listMetadata
    }
}

/// Opens, parses and describes the file. The parse is timed because M1's exit asks how slow the metadata arrays are.
public func inspectReport(path: String, options: InspectOptions = InspectOptions()) throws -> String {
    let clock = ContinuousClock()
    let start = clock.now
    let file = try GGUFFile(path: path)
    let elapsed = start.duration(to: clock.now)
    let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
    return inspectReport(of: file, parseSeconds: seconds, options: options)
}

public func inspectReport(of file: GGUFFile, parseSeconds: Double? = nil, options: InspectOptions = InspectOptions()) -> String {
    var lines: [String] = []
    func row(_ label: String, _ value: String) {
        lines.append("  " + label.padding(toLength: 22, withPad: " ", startingAt: 0) + value)
    }
    func missing(_ value: String?) -> String { value ?? "(not in the file)" }

    // File and header
    lines.append("File")
    row("path", printable(file.path))
    row("size", "\(formatByteCount(file.file.count)) (\(groupedDigits(file.file.count)) bytes)")
    let alignmentNote = file["general.alignment"] == nil ? "default" : "from general.alignment"
    row("format", "GGUF version \(file.version), alignment \(file.alignment) (\(alignmentNote))")
    row("header", "\(file.metadata.count) metadata keys, \(file.tensors.count) tensors")
    row("layout", "directory ends at byte \(groupedDigits(file.tensorDirectoryEnd)), "
        + "data starts at byte \(groupedDigits(file.dataStart))")
    if let parseSeconds {
        row("parse time", String(format: "%.1f ms", parseSeconds * 1000))
    }

    // Model hyperparameters. Their keys start with the architecture name.
    lines.append("")
    lines.append("Model")
    let architecture = file["general.architecture"]?.string
    row("architecture", missing(architecture.map { printable($0) }))
    if let name = file["general.name"]?.string { row("name", printable(name)) }
    if let architecture {
        func integer(_ suffix: String) -> Int? { file["\(architecture).\(suffix)"]?.integer }
        func number(_ value: Int?) -> String? { value.map(groupedDigits) }
        let heads = integer("attention.head_count")
        let kvHeads = integer("attention.head_count_kv")
        let width = integer("embedding_length")
        row("blocks", missing(number(integer("block_count"))))
        row("embedding width", missing(number(width)))
        var headLine = missing(number(heads))
        if let kvHeads { headLine += " query heads, \(kvHeads) key/value heads" }
        if let keyLength = integer("attention.key_length") ?? (width.flatMap { w in heads.map { w / max($0, 1) } }) {
            headLine += ", head dimension \(keyLength)"
        }
        row("attention heads", headLine)
        row("feed-forward width", missing(number(integer("feed_forward_length"))))
        if let experts = integer("expert_count") {
            row("experts", "\(experts), \(integer("expert_used_count").map(String.init) ?? "?") used per token")
        }
        row("context length", missing(number(integer("context_length"))))
        var rope = file["\(architecture).rope.freq_base"]?.float.map { "frequency base \(formatFloat($0))" } ?? "(not in the file)"
        if let dimensions = integer("rope.dimension_count") { rope += ", \(dimensions) rotary dimensions" }
        row("rope", rope)
        row("rms epsilon", missing(file["\(architecture).attention.layer_norm_rms_epsilon"]?.float.map(formatFloat)))
    }
    if let fileType = file["general.file_type"]?.integer {
        row("file type tag", "\(fileType) (informational only: kernels are chosen per tensor, never from this tag)")
    }

    // Tokenizer
    lines.append("")
    lines.append("Tokenizer")
    let tokens = file["tokenizer.ggml.tokens"]?.elements
    let model = file["tokenizer.ggml.model"]?.string
    let pre = file["tokenizer.ggml.pre"]?.string
    row("model / pre-tokenizer", "\(model.map { printable($0) } ?? "?") / \(pre.map { printable($0) } ?? "(none)")")
    row("vocabulary", tokens.map { "\(groupedDigits($0.count)) tokens" } ?? "(not in the file)")
    if let merges = file["tokenizer.ggml.merges"]?.elements { row("merges", groupedDigits(merges.count)) }
    func special(_ key: String, _ label: String) {
        guard let id = file["tokenizer.ggml.\(key)"]?.integer else { return }
        let text = tokens.flatMap { $0.indices.contains(id) ? $0[id].string : nil }
        row(label, "\(id)" + (text.map { " '\(printable($0))'" } ?? ""))
    }
    special("bos_token_id", "BOS token")
    special("eos_token_id", "EOS token")
    if let addBOS = file["tokenizer.ggml.add_bos_token"]?.boolean { row("add BOS token", addBOS ? "yes" : "no") }
    if let template = file["tokenizer.chat_template"]?.string {
        row("chat template", "present, \(groupedDigits(template.count)) characters")
    } else {
        row("chat template", "absent")
    }

    // Tensors
    lines.append("")
    let dataBytes = file.tensors.reduce(0) { $0 + $1.byteCount }
    lines.append("Tensors: \(file.tensors.count), \(formatByteCount(dataBytes)) of weights")
    var histogram: [GGMLType: (count: Int, bytes: Int)] = [:]
    for tensor in file.tensors {
        let entry = histogram[tensor.type] ?? (0, 0)
        histogram[tensor.type] = (entry.count + 1, entry.bytes + tensor.byteCount)
    }
    for type in histogram.keys.sorted(by: { $0.rawValue < $1.rawValue }) {
        let entry = histogram[type]!
        row(type.name, "\(entry.count) \(entry.count == 1 ? "tensor" : "tensors"), \(formatByteCount(entry.bytes))")
    }
    lines.append("")
    lines.append(contentsOf: options.listAllTensors ? fullTensorTable(file) : groupedTensorTable(file))

    if options.listMetadata {
        lines.append("")
        lines.append("Metadata (\(file.metadata.count) keys, in file order)")
        for key in file.metadataKeys {
            lines.append("  \(printable(key, limit: 80)) = \(file[key].map { summary(of: $0) } ?? "")")
        }
    }

    // Things worth knowing before loading the model
    let notes = warnings(for: file)
    lines.append("")
    if notes.isEmpty {
        lines.append("Warnings: none")
    } else {
        lines.append("Warnings")
        lines.append(contentsOf: notes.map { "  - \($0)" })
    }
    return lines.joined(separator: "\n") + "\n"
}

// MARK: Tables

/// One line per tensor, in file order, with where it lives.
private func fullTensorTable(_ file: GGUFFile) -> [String] {
    var lines = ["  " + pad("NAME", 36) + pad("TYPE", 9) + pad("DIMS", 22) + pad("BYTES", 15, left: true) + pad("OFFSET", 16, left: true)]
    for tensor in file.tensors {
        lines.append("  " + pad(printable(tensor.name), 36) + pad(tensor.type.name, 9) + pad(dimsText(tensor.dims), 22)
            + pad(groupedDigits(tensor.byteCount), 15, left: true) + pad(groupedDigits(tensor.offset), 16, left: true))
    }
    return lines
}

/// Tensors that differ only in their block number (`blk.0.attn_q.weight`, `blk.1.attn_q.weight`, ...) share one line.
private func groupedTensorTable(_ file: GGUFFile) -> [String] {
    struct Key: Hashable { let name: String; let type: GGMLType; let dims: [Int]; let bytes: Int }
    var order: [Key] = []
    var counts: [Key: Int] = [:]
    for tensor in file.tensors {
        let key = Key(name: printable(generalizedName(tensor.name)), type: tensor.type, dims: tensor.dims, bytes: tensor.byteCount)
        if counts[key] == nil { order.append(key) }
        counts[key, default: 0] += 1
    }
    // Names without a block number first (embeddings, final norm, head), then the per-block ones in file order.
    let ordered = order.filter { !$0.name.hasPrefix("blk.*.") } + order.filter { $0.name.hasPrefix("blk.*.") }
    var lines = ["  " + pad("NAME", 36) + pad("TYPE", 9) + pad("DIMS", 22) + pad("BYTES EACH", 15, left: true) + pad("COUNT", 7, left: true)
                 + "   (--tensors lists every tensor)"]
    for key in ordered {
        lines.append("  " + pad(key.name, 36) + pad(key.type.name, 9) + pad(dimsText(key.dims), 22)
            + pad(groupedDigits(key.bytes), 15, left: true) + pad(String(counts[key]!), 7, left: true))
    }
    return lines
}

/// "blk.12.attn_q.weight" becomes "blk.*.attn_q.weight".
private func generalizedName(_ name: String) -> String {
    let parts = name.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count > 2, parts[0] == "blk", Int(parts[1]) != nil else { return name }
    return (["blk", "*"] + parts.dropFirst(2)).joined(separator: ".")
}

// MARK: Warnings

private func warnings(for file: GGUFFile) -> [String] {
    var notes: [String] = []
    if file.tensor(named: "output.weight") == nil, file.tensor(named: "token_embd.weight") != nil {
        notes.append("no output.weight: the output head is tied to token_embd.weight (plan C9)")
    }
    // Quantized weight matrices only: norms and biases are 1-D, and routers are deliberately kept in F32.
    let quantized = file.tensors.filter { $0.dims.count >= 2 && $0.type.blockSize > 1 }
    let kinds = Dictionary(grouping: quantized, by: \.type)
    if kinds.count > 1 {
        let parts = kinds.keys.sorted { $0.rawValue < $1.rawValue }.map { "\(kinds[$0]!.count) × \($0.name)" }
        var note = "the weight matrices use \(kinds.count) quantization formats (\(parts.joined(separator: ", "))); "
            + "kernels must be chosen per tensor (plan C10)"
        if let rare = kinds.values.min(by: { $0.count < $1.count }), rare.count <= 3 {
            note += ". Minority: " + rare.map { printable($0.name) }.joined(separator: ", ")
        }
        notes.append(note)
    }
    // Formats without a CPU decoder in this build: the model cannot be run until they exist.
    let undecodable = Dictionary(grouping: file.tensors.filter { !$0.type.hasCPUDecoder }, by: \.type)
    if !undecodable.isEmpty {
        let parts = undecodable.keys.sorted { $0.rawValue < $1.rawValue }.map { type -> String in
            let tensors = undecodable[type]!
            let names = tensors.count <= 3 ? ": " + tensors.map { printable($0.name) }.joined(separator: ", ") : ""
            return "\(type.name) × \(tensors.count)\(names)"
        }
        notes.append("this build cannot decode \(parts.joined(separator: "; ")), so the model cannot be run yet")
    }
    if file.trailingByteCount > 0 {
        notes.append("\(groupedDigits(file.trailingByteCount)) bytes follow the last tensor (the directory does not describe them)")
    }
    if file["general.architecture"]?.string == nil {
        notes.append("general.architecture is missing, so the model cannot be matched to an architecture")
    }
    return notes
}

// MARK: Text helpers

private func pad(_ text: String, _ width: Int, left: Bool = false) -> String {
    let gap = max(0, width - text.count)
    return left ? String(repeating: " ", count: gap) + text : text + String(repeating: " ", count: gap)
}

private func dimsText(_ dims: [Int]) -> String { "[" + dims.map(String.init).joined(separator: ", ") + "]" }

private func formatFloat(_ value: Double) -> String { String(format: "%g", value) }

/// A string from the file, made safe to print: control characters become \u{..}, long text is cut.
func printable(_ text: String, limit: Int = 120) -> String {
    var result = ""
    var count = 0
    for scalar in text.unicodeScalars {
        if count == limit { result += "…"; break }
        let value = scalar.value
        if value < 0x20 || (0x7F...0x9F).contains(value) {
            result += "\\u{" + String(value, radix: 16, uppercase: true) + "}"
        } else {
            result.unicodeScalars.append(scalar)
        }
        count += 1
    }
    return result
}

/// One line describing a metadata value; arrays show their length and first elements.
private func summary(of value: GGUFValue) -> String {
    switch value {
    case .string(let text): return "\"\(printable(text, limit: 70))\""
    case .bool(let flag): return flag ? "true" : "false"
    case .float32(let number): return formatFloat(Double(number))
    case .float64(let number): return formatFloat(number)
    case .uint8(let number): return String(number)
    case .int8(let number): return String(number)
    case .uint16(let number): return String(number)
    case .int16(let number): return String(number)
    case .uint32(let number): return String(number)
    case .int32(let number): return String(number)
    case .uint64(let number): return String(number)
    case .int64(let number): return String(number)
    case .array(let element, let values):
        let preview = values.prefix(3).map { summary(of: $0) }.joined(separator: ", ")
        return "array of \(element) [\(groupedDigits(values.count))]" + (values.isEmpty ? "" : ": \(preview)" + (values.count > 3 ? ", ..." : ""))
    }
}
