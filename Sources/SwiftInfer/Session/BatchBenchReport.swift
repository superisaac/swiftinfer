// `swiftinfer bench --batch`: what does decoding several sequences at once buy? (M13; plan 7.12; course P045, P047)
//
// One decode step of one sequence reads every weight of the model to do one token's worth of arithmetic, so it is bound by memory
// bandwidth and most of the GPU's arithmetic sits idle. A forward pass over B sequences reads those weights once per tile of
// `StepEncoder.gemvBatchMax` tokens whatever B is, so the tokens per second of the whole batch should grow close to B-fold while B is
// small, and flatten when the pass stops being bound by the weights. This report measures where that happens on this machine and this
// model, with the rules of `bench`: what is measured and what is modeled are labeled apart, a debug build is flagged, and the first
// pass over the weights (which reads them from disk) is not in any number.
//
// It prints three things:
//   1. a table: for each batch size, how long a forward pass takes and how many tokens per second the batch and each sequence get;
//   2. the check that the speed is not bought with different answers: every sequence of every batch generated, token for token, what
//      it generates alone through the single-token `step` (the contract of `BatchDecoderBackend`, on this model and these prompts);
//   3. prefill: one prompt run one token at a time (plan decision D6) and in chunks, with the logits of the last token compared.
//
// The timed part is the forward pass, `stepBatch` (or `step` for the single-token row): sampling a greedy token is a pass over the
// vocabulary on the CPU and is not counted, and neither is the scheduler. A server's tokens per second is lower by those.

import Foundation

public struct BatchBenchOptions: Sendable {
    /// The prompt of the first sequence; the others take their prompts from a fixed list, so that the sequences differ (a batch of
    /// identical prompts would send every token of a mixture-of-experts model to the same experts and flatter the result).
    public var prompt = "Once upon a time"
    /// Greedy tokens every sequence generates in each run.
    public var decodeTokens = 64
    public var backend = BackendKind.metal
    public var contextLength: Int?
    public var batchSizes = [1, 2, 4, 8, 16]
    /// The length of the prompt of the prefill section, in tokens. 0 leaves the section out.
    public var prefillTokens = 128

    public init() {}
}

public enum BatchBenchError: Error, Equatable, CustomStringConvertible {
    case invalidBatchSizes([Int])

    public var description: String {
        switch self {
        case .invalidBatchSizes(let sizes):
            return "--batch wants batch sizes of 1 or more, separated by commas, but got \(sizes.isEmpty ? "none" : sizes.map(String.init).joined(separator: ","))"
        }
    }
}

private let promptCorpus = [
    "Once upon a time", "The capital of France is", "In a hole in the ground there lived a hobbit.", "def fibonacci(n):",
    "Why is the sky blue?", "The quick brown fox", "To be, or not to be,", "Water boils at a temperature of",
    "The largest planet in the solar system is", "Photosynthesis is the process by which", "In 1969, humans first",
    "A haiku about autumn:", "The theory of relativity states that", "How do I bake bread?", "Translate to French: good morning",
    "The three primary colors are",
]

/// `count` different prompts, the first one the caller's.
private func benchPrompts(first: String, count: Int) -> [String] {
    var texts = [first] + promptCorpus.filter { $0 != first }
    var round = 2
    while texts.count < count {
        texts += promptCorpus.map { "\($0) (\(round))" }
        round += 1
    }
    return Array(texts.prefix(count))
}

/// One run of B sequences, `decodeTokens` greedy tokens each, timed pass by pass.
private struct BatchRun {
    var passSeconds: [Double] = []
    var gpuSeconds: [Double] = []
    var dispatches = 0
    var generated: [[Int]] = []
}

public func runBatchBench(path: String, options: BatchBenchOptions) throws -> String {
    guard !options.batchSizes.isEmpty, options.batchSizes.allSatisfy({ $0 >= 1 }) else {
        throw BatchBenchError.invalidBatchSizes(options.batchSizes)
    }
    guard options.decodeTokens >= 1 else { throw SessionError.invalidMaxTokens(options.decodeTokens) }
    if let context = options.contextLength, context < 1 { throw GenerateError.invalidContext(context) }

    let clock = ContinuousClock()
    let loadStart = clock.now
    let file = try GGUFFile(path: path)
    let weights = try ModelWeights(file: file)
    let tokenizer = try Tokenizer(file: file)
    let config = weights.config
    let widest = options.batchSizes.max()!
    let prompts = try benchPrompts(first: options.prompt, count: widest).map {
        try tokenizer.encode($0, addSpecial: true, parseSpecial: true)
    }
    guard prompts.allSatisfy({ !$0.isEmpty }) else { throw SessionError.emptyPrompt }
    let longest = prompts.map(\.count).max()!
    let shortest = prompts.map(\.count).min()!

    // The prefill section's prompt: a sentence repeated until it is long enough, cut to exactly the length asked for.
    var prefillPrompt: [Int] = []
    if options.prefillTokens > 0 {
        var text = promptCorpus[2]
        while prefillPrompt.count < options.prefillTokens {
            prefillPrompt = try tokenizer.encode(text, addSpecial: true, parseSpecial: false)
            text += " " + promptCorpus[prefillPrompt.count % promptCorpus.count]
        }
        prefillPrompt = Array(prefillPrompt.prefix(options.prefillTokens))
    }
    let needed = max(longest + options.decodeTokens, prefillPrompt.count + 1)
    let capacity = options.contextLength ?? max(1, min(config.contextLength, needed))
    guard longest + options.decodeTokens <= capacity else {
        throw SessionError.promptTooLong(tokens: longest + options.decodeTokens, capacity: capacity)
    }
    guard prefillPrompt.count <= capacity else { throw SessionError.promptTooLong(tokens: prefillPrompt.count, capacity: capacity) }
    // A prefill chunk and a decode batch share the batch limit.
    let maxBatch = max(widest, 32)

    // The two ways in: the batch path, and the single-token step it is held to.
    let batch: any BatchDecoderBackend
    let soloReset: () throws -> Void
    let soloStep: (Int, Int) throws -> [Float]
    let metal: MetalModel?
    let backendRows: [(String, String)]
    switch options.backend {
    case .cpu:
        batch = try CPUBatchModel(weights: weights, capacity: capacity, slots: widest, maxBatchSize: maxBatch)
        let single = CPUSolo(try CPUModel(weights: weights, capacity: capacity))
        soloReset = { try single.model.truncateCache(to: 0) }
        soloStep = { try single.model.step(token: $0, position: $1) }
        metal = nil
        backendRows = [("backend", "cpu: the readable reference; its batch is the single-token step run once per sequence, so it cannot go faster with B")]
    case .metal:
        let model = try MetalModel(weights: weights, capacity: capacity, slots: widest, maxBatch: maxBatch)
        metal = model
        batch = model
        soloReset = { try model.truncateCache(to: 0) }
        soloStep = { try model.step(token: $0, position: $1) }
        backendRows = [("backend", "metal: \(model.context.device.name), one command buffer per forward pass")]
    }
    let loadSeconds = seconds(loadStart.duration(to: clock.now))

    // 1. The single-token path, alone, for every prompt. These runs come first: they use slot 0, which the batches use too, and
    //    they are what every batched sequence must equal. They also read every weight from disk once, so the timed runs are warm.
    var soloTokens: [[Int]] = []
    var soloTimes: [Double] = []
    var soloGPU: [Double] = []
    for (index, prompt) in prompts.enumerated() {
        try soloReset()
        var logits: [Float] = []
        for (position, token) in prompt.enumerated() { logits = try soloStep(token, position) }
        var generated: [Int] = []
        for step in 0..<options.decodeTokens {
            let token = ErrorMetrics.firstMaximum(logits)
            generated.append(token)
            let start = clock.now
            logits = try soloStep(token, prompt.count + step)
            if index == 0 {
                soloTimes.append(seconds(start.duration(to: clock.now)))
                if let timing = metal?.lastStepTiming { soloGPU.append(timing.gpuSeconds) }
            }
        }
        soloTokens.append(generated)
    }
    let soloDispatches = metal?.lastDispatchCount ?? 0

    // 2. The batched runs: all prompts are prefilled together, one token of each per pass, and then every sequence decodes at once.
    func run(_ size: Int) throws -> BatchRun {
        for slot in 0..<size { try batch.truncateCache(slot: slot, to: 0) }
        var next = [Int](repeating: 0, count: size)
        for round in 0..<prompts[0..<size].map(\.count).max()! {
            var items: [BatchItem] = []
            var owners: [Int] = []
            for index in 0..<size where round < prompts[index].count {
                let last = round == prompts[index].count - 1
                items.append(BatchItem(slot: index, token: prompts[index][round], position: round, wantsLogits: last))
                if last { owners.append(index) }
            }
            for (row, owner) in zip(try batch.stepBatch(items), owners) { next[owner] = ErrorMetrics.firstMaximum(row) }
        }
        var result = BatchRun()
        result.generated = [[Int]](repeating: [], count: size)
        for step in 0..<options.decodeTokens {
            for index in 0..<size { result.generated[index].append(next[index]) }
            let items = (0..<size).map { BatchItem(slot: $0, token: next[$0], position: prompts[$0].count + step) }
            let start = clock.now
            let rows = try batch.stepBatch(items)
            result.passSeconds.append(seconds(start.duration(to: clock.now)))
            if let timing = metal?.lastStepTiming { result.gpuSeconds.append(timing.gpuSeconds) }
            result.dispatches = metal?.lastDispatchCount ?? 0
            for (index, row) in rows.enumerated() { next[index] = ErrorMetrics.firstMaximum(row) }
        }
        return result
    }
    var runs: [(size: Int, run: BatchRun)] = []
    for size in options.batchSizes { runs.append((size, try run(size))) }

    // The report
    var lines: [String] = []
    func row(_ label: String, _ value: String) { lines.append(label.padding(toLength: 14, withPad: " ", startingAt: 0) + value) }
    func ms(_ seconds: Double) -> String { String(format: "%.2f ms", seconds * 1000) }

    let name = URL(fileURLWithPath: path).lastPathComponent
    row("model", "\(printable(name)) (\(config.architecture), \(config.blockCount) blocks, \(weights.outputIsTied ? "tied" : "separate") output head"
        + (config.isMoE ? ", \(config.expertUsedCount) of \(config.expertCount) experts per token)" : ")"))
    for (label, value) in backendRows { row(label, value) }
    #if DEBUG
    row("build", "DEBUG: quote the numbers of a release build (swift run -c release); the library is optimized either way (plan D17)")
    #else
    row("build", "release")
    #endif
    row("load", String(format: "%.0f ms", loadSeconds * 1000))
    row("KV cache", "\(widest) slots of \(groupedDigits(capacity)) positions, \(formatByteCount(batch.kvLayout.budgetBytes))")
    row("prompts", "\(widest) different prompts of \(shortest) to \(longest) tokens; every sequence generates \(options.decodeTokens) greedy tokens in each run")
    row("timed", "the forward pass only (`stepBatch`, or `step` for the first row): the greedy choice and the scheduler are not in the numbers")
    lines.append("")

    // The table
    let traffic = weights.trafficModel
    let meanContext = (prompts.map(\.count).reduce(0, +) / prompts.count) + options.decodeTokens / 2 + 1
    let tile = StepEncoder.gemvBatchMax
    let widths = [18, 10, 17, 10, 13, 13, 12]
    func cells(_ values: [String]) -> String {
        zip(values, widths + [0]).map { $0.padding(toLength: max($1, $0.count), withPad: " ", startingAt: 0) }.joined(separator: " ")
    }
    lines.append(cells(["[measured] decode", "pass", "dispatches", "GPU busy", "batch tok/s", "per sequence", "vs single", "bandwidth [modeled bytes / measured GPU time]"]))
    func tableRow(_ label: String, times: [Double], gpu: [Double], dispatches: Int, size: Int, baseline: Double?, bytes: Int) -> Double {
        let statistics = StepStatistics(times)
        let perSecond = statistics.total > 0 ? Double(size * statistics.count) / statistics.total : 0
        let perSequence = statistics.total > 0 ? Double(statistics.count) / statistics.total : 0
        let busy = StepStatistics(gpu).mean
        lines.append(cells([
            label, ms(statistics.median), dispatches > 0 ? "\(dispatches)" : "n/a", gpu.isEmpty ? "n/a" : ms(busy),
            String(format: "%.0f", perSecond), String(format: "%.1f", perSequence),
            baseline.map { $0 > 0 ? String(format: "%.2fx", perSecond / $0) : "n/a" } ?? "baseline",
            gpu.isEmpty || busy <= 0 ? "n/a" : String(format: "%.0f GB/s", Double(bytes) / busy / 1e9),
        ]))
        return perSecond
    }
    let baseline = tableRow("single-token step", times: soloTimes, gpu: soloGPU, dispatches: soloDispatches, size: 1, baseline: nil,
                            bytes: traffic.bytesPerToken(contextLength: meanContext))
    for (size, result) in runs {
        _ = tableRow("batch of \(size)", times: result.passSeconds, gpu: result.gpuSeconds, dispatches: result.dispatches, size: size,
                     baseline: baseline, bytes: traffic.bytesPerBatchStep(batch: size, contextLength: meanContext, tile: tile))
    }
    row("modeled", "the weights are read once per tile of \(tile) tokens, so a pass of up to \(tile) sequences reads them once"
        + (config.isMoE ? "; each token reads its own experts (the kernels do not group tokens by expert), so a mixture of experts gains less" : ""))
    lines.append("")

    // The check
    var mismatch: String?
    for (size, result) in runs where mismatch == nil {
        for index in 0..<size where result.generated[index] != soloTokens[index] {
            let at = zip(result.generated[index], soloTokens[index]).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? 0
            mismatch = "batch of \(size), sequence \(index), token \(at): \(result.generated[index][at]) in the batch, \(soloTokens[index][at]) alone"
            break
        }
    }
    if let mismatch {
        row("parity", "FAIL: " + mismatch)
    } else {
        row("parity", "PASS: in every batch size, every sequence generated the \(options.decodeTokens) tokens that it generates alone through the single-token step")
    }

    // 3. Prefill
    if !prefillPrompt.isEmpty {
        lines.append("")
        let count = prefillPrompt.count
        func rate(_ seconds: Double) -> String { seconds > 0 ? String(format: "%.0f tokens/s", Double(count) / seconds) : "n/a" }
        // The single-token path, as the session prefills (decision D6), twice: the second is the one that counts.
        var aloneLogits: [Float] = []
        var aloneSeconds = 0.0
        for _ in 0..<2 {
            try soloReset()
            let start = clock.now
            for (position, token) in prefillPrompt.enumerated() { aloneLogits = try soloStep(token, position) }
            aloneSeconds = seconds(start.duration(to: clock.now))
        }
        row("prefill", "[measured] a prompt of \(count) tokens, one token per pass (decision D6, the session's way): \(ms(aloneSeconds)) = \(rate(aloneSeconds))")
        var chunkLogits: [(chunk: Int, equal: Bool)] = []
        for chunk in [4, 16, 32] where chunk <= maxBatch && chunk < count {
            var elapsed = 0.0
            var last: [Float] = []
            for _ in 0..<2 {
                try batch.truncateCache(slot: 0, to: 0)
                let start = clock.now
                var position = 0
                while position < count {
                    let size = min(chunk, count - position)
                    let items = (position..<position + size).map {
                        BatchItem(slot: 0, token: prefillPrompt[$0], position: $0, wantsLogits: $0 == count - 1)
                    }
                    let rows = try batch.stepBatch(items)
                    if let final = rows.last { last = final }
                    position += size
                }
                elapsed = seconds(start.duration(to: clock.now))
            }
            chunkLogits.append((chunk, last == aloneLogits))
            row("", "[measured] in chunks of \(chunk): \(ms(elapsed)) = \(rate(elapsed))"
                + (aloneSeconds > 0 && elapsed > 0 ? String(format: ", %.1fx the single-token prefill", aloneSeconds / elapsed) : ""))
        }
        if chunkLogits.allSatisfy(\.equal) {
            row("", "the logits of the last token are bit-for-bit the single-token path's, for every chunk size")
        } else {
            row("", "FAIL: the logits of the last token differ from the single-token path's for chunks of "
                + chunkLogits.filter { !$0.equal }.map { String($0.chunk) }.joined(separator: ", "))
        }
    }
    return lines.joined(separator: "\n") + "\n"
}

/// The CPU model is a struct and the closures of `runBatchBench` share one instance of it.
private final class CPUSolo {
    var model: CPUModel
    init(_ model: CPUModel) { self.model = model }
}

private func seconds(_ duration: Duration) -> Double {
    Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
}
