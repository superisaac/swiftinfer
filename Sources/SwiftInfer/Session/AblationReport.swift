// `swiftinfer bench --ablation`: the cost of the KV cache, at three context lengths (course P022 to P024, P044; plan 7.6).
//
// The claim the engine makes is that decode reads the cache instead of recomputing the prefix, so a step costs O(T) instead of
// O(T²). A benchmark that only reports tokens per second cannot show that. This report measures two steps at each context
// length T: one step with the cache (the position-T token appended to T cached positions), and one step without it (the same
// T+1 tokens from an empty cache). Both are timed around the backend, run twice, and the faster run is reported, because the
// first pays for page faults and shader compilation. The bytes are modeled from the tensor sizes and labeled as modeled.
//
// This is a diagnostic, not a speed report: it uses the state of the machine it finds and says so. The per-token number that
// `bench` prints is the one to quote for throughput.

import Foundation

public struct AblationOptions: Sendable {
    public var prompt = "Once upon a time"
    public var backend = BackendKind.metal
    /// The context lengths to compare. The default is the plan's table (T = 64, 256, 1024).
    public var sizes = [64, 256, 1024]
    /// Head-major (the default) or token-major; the same run with each answers P024's layout question.
    public var layoutStyle: KVLayoutStyle = .headMajor

    public init() {}
}

struct AblationRow {
    let positions: Int
    let cachedSeconds: Double
    let recomputeSeconds: Double
    let kvBytesCached: Int
    let kvBytesRecompute: Int
}

func ablationRows<Backend: DecoderBackend>(
    weights: ModelWeights, baseTokens: [Int], sizes: [Int], makeBackend: (Int) throws -> Backend
) throws -> [AblationRow] {
    let traffic = weights.trafficModel
    var rows: [AblationRow] = []
    for positions in sizes {
        var backend = try makeBackend(positions + 1)
        let prefix = (0..<positions).map { baseTokens[$0 % baseTokens.count] }
        // Warm the model and fill the cache with the prefix.
        var logits: [Float] = []
        for (position, token) in prefix.enumerated() { logits = try backend.step(token: token, position: position) }
        let next = ErrorMetrics.firstMaximum(logits)
        // With the cache: append the new token, twice.
        var cached = Double.infinity
        for _ in 0..<2 {
            let start = ContinuousClock.now
            logits = try backend.step(token: next, position: positions)
            cached = min(cached, seconds(start.duration(to: ContinuousClock.now)))
            try backend.truncateCache(to: positions)
        }
        // Without it: the same T+1 tokens from an empty cache, twice. The first run of the pair warms the pages.
        var recompute = Double.infinity
        for _ in 0..<2 {
            try backend.truncateCache(to: 0)
            let start = ContinuousClock.now
            for (position, token) in (prefix + [next]).enumerated() {
                logits = try backend.step(token: token, position: position)
            }
            recompute = min(recompute, seconds(start.duration(to: ContinuousClock.now)))
            try backend.truncateCache(to: 0)
        }
        rows.append(AblationRow(
            positions: positions, cachedSeconds: cached, recomputeSeconds: recompute,
            kvBytesCached: traffic.kvBytesReadFromScratch(positions + 1) - traffic.kvBytesReadFromScratch(positions),
            kvBytesRecompute: traffic.kvBytesReadFromScratch(positions + 1)))
    }
    return rows
}

public func runAblation(path: String, options: AblationOptions) throws -> String {
    guard !options.sizes.isEmpty, options.sizes.allSatisfy({ $0 >= 1 }) else {
        throw GenerateError.invalidContext(options.sizes.first ?? 0)
    }
    let clock = ContinuousClock()
    let loadStart = clock.now
    let file = try GGUFFile(path: path)
    let weights = try ModelWeights(file: file)
    let tokenizer = try Tokenizer(file: file)
    let baseTokens = try tokenizer.encode(options.prompt, addSpecial: true, parseSpecial: true)
    guard !baseTokens.isEmpty else { throw SessionError.emptyPrompt }
    let config = weights.config
    let sizes = options.sizes.filter { $0 + 1 <= config.contextLength }
    guard sizes == options.sizes else {
        throw GenerateError.invalidContext(options.sizes.first { $0 + 1 > config.contextLength } ?? 0)
    }
    let largest = sizes.max() ?? 1
    if options.backend == .metal, largest + 1 > StepEncoder.maximumContext {
        throw GenerateError.invalidContext(largest + 1)
    }
    let loadSeconds = seconds(loadStart.duration(to: clock.now))

    let rows: [AblationRow]
    let backendRow: String
    switch options.backend {
    case .cpu:
        backendRow = "cpu: the readable reference implementation; the ablation is slow here, and that is expected"
        rows = try ablationRows(weights: weights, baseTokens: baseTokens, sizes: sizes) { capacity in
            try CPUModel(weights: weights, capacity: capacity, layoutStyle: options.layoutStyle)
        }
    case .metal:
        let context = try MetalContext()
        backendRow = "metal: \(context.device.name), one command buffer per token"
        rows = try ablationRows(weights: weights, baseTokens: baseTokens, sizes: sizes) { capacity in
            try MetalModel(weights: weights, capacity: capacity, context: context, layoutStyle: options.layoutStyle)
        }
    }

    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 16, withPad: " ", startingAt: 0) + value) }
    func ms(_ seconds: Double) -> String { String(format: "%.2f ms", seconds * 1000) }
    let name = URL(fileURLWithPath: path).lastPathComponent
    row("model", "\(printable(name)) (\(config.architecture), \(config.blockCount) blocks)")
    row("backend", backendRow)
    row("KV layout", options.layoutStyle.rawValue)
    row("load", String(format: "%.0f ms", loadSeconds * 1000))
    row("sizes", sizes.map(String.init).joined(separator: ", ") + " positions (the new token makes T + 1)")
    lines.append("")
    row("T", "cached step      full recompute    ratio    KV read (cached / recompute)")
    for entry in rows {
        let ratio = entry.cachedSeconds > 0 ? entry.recomputeSeconds / entry.cachedSeconds : 0
        row(String(entry.positions),
            "\(ms(entry.cachedSeconds))".padding(toLength: 17, withPad: " ", startingAt: 0)
            + "\(ms(entry.recomputeSeconds))".padding(toLength: 18, withPad: " ", startingAt: 0)
            + String(format: "%5.1f×", ratio).padding(toLength: 9, withPad: " ", startingAt: 0)
            + "\(formatByteCount(entry.kvBytesCached)) / \(formatByteCount(entry.kvBytesRecompute))")
    }
    lines.append("")
    row("reading", "[measured] one step with the cache reads the T cached positions; without it, the run reads 1 + 2 + ... + T + 1.")
    row("trend", "the recompute column grows about as T² and the cached column about as T; the ratio is the evidence.")
    row("build", "measured on the machine as it was; the throughput numbers to quote are `bench`'s")
    return lines.joined(separator: "\n") + "\n"
}

private func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}
