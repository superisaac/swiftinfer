// swiftinfer: the command-line entry point.
// Arguments are parsed by hand (plan decision D1): a few lines per command are easier to read than a framework.

import Foundation
import SwiftInfer

let usage = """
swiftinfer: an educational LLM inference engine in Swift and Metal

Usage:
  swiftinfer inspect FILE [--tensors] [--metadata]
                                    What a GGUF file says about itself: architecture, tokenizer, tensors, warnings.
                                    --tensors lists every tensor; --metadata lists every metadata key.
  swiftinfer tokenize FILE TEXT [--ids] [--no-parse-special] [--no-bos] [--skip-missing-bytes]
  swiftinfer tokenize FILE --stdin [same options]
                                    The token IDs of TEXT (or of standard input) under the tokenizer in FILE, one per
                                    line with what each token writes. --ids prints llama-tokenize's list format.
                                    --no-parse-special: do not recognize control tokens such as <|im_end|> in the text.
                                    --no-bos: add no BOS/EOS token even if the model asks for one.
                                    --skip-missing-bytes: drop bytes the vocabulary has no token for (llama.cpp does);
                                    the default is an error, because a dropped byte silently changes the prompt.
  swiftinfer tokenize FILE --info   What the tokenizer in FILE contains, including every special token.
  swiftinfer generate FILE --prompt TEXT [--max-tokens N] [--backend cpu|metal] [--temp T] [--top-k K] [--top-p P]
                      [--seed S] [--ctx N] [--no-kv-cache] [--trace-moe] [--no-parse-special] [--special]
                                    Continue TEXT with the model in FILE. The generated text goes to standard output and a
                                    report (cache size, prefill and decode speed, why it stopped) to standard error.
                                    --max-tokens N   stop after N new tokens (default 64)
                                    --temp T         0 is greedy (the default); above 0, sample at temperature T
                                    --top-k K, --top-p P   keep only the K likeliest tokens / the likeliest tokens that add up to P
                                    --seed S         makes sampling repeatable (default 0)
                                    --ctx N          context size in tokens (default: the prompt plus --max-tokens)
                                    --no-kv-cache    recompute the whole prefix at every step (the ablation of plan 7.6)
                                    --trace-moe      print each layer's selected experts and weights, then an expert histogram
                                    --no-parse-special   treat <|im_start|> and friends in TEXT as ordinary text
                                    --special        write control tokens into the output
                                    --backend        cpu (the default) is the readable reference; metal runs on the GPU
  swiftinfer serve FILE [--host 127.0.0.1] [--port 8080] [--backend cpu|metal] [--preset smollm2|olmoe]
                      [--ctx N] [--slots N] [--batch-tokens N] [--prefill-chunk N] [--model-name NAME] [--api-key KEY]
                      [--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--max-body BYTES] [--log-bodies]
                                    An OpenAI-compatible HTTP server: GET /v1/models, POST /v1/chat/completions and
                                    POST /v1/responses, JSON or SSE. Loopback by default; no TLS.
                                    Requests that arrive together run together: each takes a KV cache slot, and every
                                    forward pass advances all running requests (continuous batching, plan 7.12).
                                    --ctx N            positions per request (default: the model's context, at most 4096 on Metal)
                                    --slots N          requests that run at once (default 4 on Metal, 1 on the CPU); more wait
                                                       in a queue. Each slot reserves --ctx positions of KV cache.
                                    --batch-tokens N   tokens per forward pass (default 32, or the slots if more)
                                    --prefill-chunk N  prompt tokens of one request per forward pass (default 16)
  swiftinfer chat FILE [--preset smollm2|olmoe] [--max-tokens N] [--backend cpu|metal] [--temp T] [--top-k K]
                      [--top-p P] [--seed S] [--ctx N] [--no-kv-cache]
                                    A conversation on standard input and output: each line is a user message, the reply goes to
                                    standard output, and a per-turn report (tokens reused and prefilled) to standard error.
                                    A blank line is ignored; /exit quits; /reset forgets the conversation and the cache.
                                    The preset is inferred from the architecture; --preset overrides it.
  swiftinfer repl FILE [--preset smollm2|olmoe] [--max-tokens N] [--backend cpu|metal] [--temp T] [--top-k K]
                      [--top-p P] [--seed S] [--ctx N] [--no-kv-cache] [--system TEXT]
                                    An interactive, ollama-like REPL: each line is a user message and the reply streams to
                                    standard output token by token. A line of \"\"\" opens and closes multiline input.
                                    /help lists the commands (/show, /set KEY VALUE, /clear, /bye). Prompts are written to
                                    standard error only when standard input is a terminal; statistics go to standard error.
                                    --system TEXT sets a system message, kept across /clear.
  swiftinfer check [FILE] [--prompt TEXT] [--tokens N]
                                    Parity of every Metal kernel with its CPU function on random data. With FILE, also the
                                    first N tokens (default 8) of a prompt through both models, every named intermediate
                                    compared in order; a mismatch names the first kernel that is wrong. Exit status 1 on failure.
  swiftinfer bench FILE [--prompt TEXT] [--tokens N] [--backend metal|cpu] [--ctx N] [--kv-layout headMajor|tokenMajor]
                      [--ablation] [--ablation-sizes 64,256,1024] [--batch 1,2,4,8,16] [--prefill-tokens N]
                                    How fast the model decodes: the prompt, then N greedy tokens (default 128), run twice.
                                    Every figure is labeled measured or modeled; the Metal run is also compared with the CPU
                                    model on the first prompt tokens. Use a release build for numbers you want to quote.
                                    --kv-layout compares the two KV cache orders (plan P024).
                                    --ablation prints one cached step against one full recompute at each size instead,
                                    the O(T) versus O(T²) table (M6, plan 7.6).
                                    --batch prints the tokens per second of B sequences decoding in one forward pass, for each
                                    B in the list, against the single-token step, checks that every sequence generates what it
                                    generates alone, and times prefill in chunks (M13, plan 7.12). --prompt is the first
                                    sequence's prompt, --tokens the tokens each generates (default 64 here), and
                                    --prefill-tokens the prompt length of the prefill section (default 128, 0 to skip it).
  swiftinfer metal-info [--quick]   GPU limits, runtime shader compile, memory bandwidth, dispatch cost
  swiftinfer roofline [--rows N] [--columns N] [--format q8_0|q4_0|f32] [--repetitions N]
                                    One large GEMV many times, against the streaming-read probe (M9a's measurement)
  swiftinfer shader-source          The Metal source exactly as the library compiles it (used by scripts/check-shaders.sh).
  swiftinfer help                   Show this text

Run release builds (swift run -c release swiftinfer ...) when you care about the numbers.

"""

/// Prints `error: ...` to standard error and exits with status 1.
func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

/// Hands out the arguments one at a time, so that an option can take the argument after it as its value.
struct ArgumentReader {
    private let arguments: [String]
    private var position = 0

    init(_ arguments: [String]) { self.arguments = arguments }

    mutating func next() -> String? {
        guard position < arguments.count else { return nil }
        defer { position += 1 }
        return arguments[position]
    }

    /// The value of `option`: the next argument. Fails with a message when there is none.
    mutating func value(for option: String) -> String {
        guard let value = next() else { fail("\(option) needs a value. Run 'swiftinfer help'.") }
        return value
    }

    mutating func integer(for option: String) -> Int {
        let text = value(for: option)
        guard let number = Int(text) else { fail("\(option) needs a whole number, but got '\(text)'.") }
        return number
    }

    mutating func number(for option: String) -> Double {
        let text = value(for: option)
        guard let number = Double(text), number.isFinite else { fail("\(option) needs a number, but got '\(text)'.") }
        return number
    }
}

let arguments = Array(CommandLine.arguments.dropFirst())

switch arguments.first {
case nil, "help", "--help", "-h":
    print(usage, terminator: "")

case "inspect":
    var path: String?
    var options = InspectOptions()
    for argument in arguments.dropFirst() {
        switch argument {
        case "--tensors": options.listAllTensors = true
        case "--metadata": options.listMetadata = true
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for inspect. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("inspect takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("inspect needs a GGUF file: swiftinfer inspect FILE") }
    do {
        print(try inspectReport(path: path, options: options), terminator: "")
    } catch {
        fail("\(error)")
    }

case "tokenize":
    var path: String?
    var text: String?
    var readStandardInput = false
    var showInfo = false
    var options = TokenizeOptions()
    for argument in arguments.dropFirst() {
        switch argument {
        case "--ids": options.idsOnly = true
        case "--no-parse-special": options.parseSpecial = false
        case "--no-bos": options.addSpecial = false
        case "--skip-missing-bytes": options.skipMissingBytes = true
        case "--stdin": readStandardInput = true
        case "--info": showInfo = true
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for tokenize. Run 'swiftinfer help'.")
        default:
            if path == nil {
                path = argument
            } else if text == nil {
                text = argument
            } else {
                fail("tokenize takes a file and one text, but got an extra argument '\(argument)'. Quote the text, or use --stdin.")
            }
        }
    }
    guard let path else { fail("tokenize needs a GGUF file: swiftinfer tokenize FILE TEXT") }
    do {
        if showInfo {
            if text != nil || readStandardInput { fail("--info takes no text.") }
            print(try tokenizerInfoReport(path: path), terminator: "")
        } else {
            if readStandardInput && text != nil { fail("give either TEXT or --stdin, not both.") }
            if readStandardInput {
                // Exactly the bytes of standard input, including a final newline: that is what llama-tokenize --stdin does.
                let data = FileHandle.standardInput.readDataToEndOfFile()
                guard let input = String(validating: data, as: UTF8.self) else { fail("standard input is not valid UTF-8.") }
                text = input
            }
            guard let text else { fail("tokenize needs a text: swiftinfer tokenize FILE TEXT (or --stdin, or --info).") }
            print(try tokenizeReport(path: path, text: text, options: options), terminator: "")
        }
    } catch {
        fail("\(error)")
    }

case "generate":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var prompt: String?
    var maxTokens = 64
    var backend = BackendKind.cpu
    var sampling = SamplingParams()
    var contextLength: Int?
    var parseSpecial = true
    var renderSpecial = false
    var usesCache = true
    var traceMoE = false
    while let argument = reader.next() {
        switch argument {
        case "--prompt": prompt = reader.value(for: argument)
        case "--max-tokens": maxTokens = reader.integer(for: argument)
        case "--temp": sampling.temperature = reader.number(for: argument)
        case "--top-k":
            let value = reader.integer(for: argument)
            sampling.topK = value == 0 ? nil : value          // 0 switches top-k off, as in llama.cpp
        case "--top-p": sampling.topP = reader.number(for: argument)
        case "--seed":
            let text = reader.value(for: argument)
            guard let seed = UInt64(text) else { fail("--seed needs a non-negative whole number, but got '\(text)'.") }
            sampling.seed = seed
        case "--ctx": contextLength = reader.integer(for: argument)
        case "--backend":
            let name = reader.value(for: argument)
            guard let kind = BackendKind(rawValue: name) else {
                fail("--backend must be one of \(BackendKind.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            backend = kind
        case "--no-kv-cache": usesCache = false
        case "--trace-moe": traceMoE = true
        case "--no-parse-special": parseSpecial = false
        case "--special": renderSpecial = true
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for generate. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("generate takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("generate needs a GGUF file: swiftinfer generate FILE --prompt TEXT") }
    guard let prompt else { fail("generate needs a prompt: swiftinfer generate FILE --prompt TEXT") }
    var options = GenerateOptions(prompt: prompt)
    options.maxTokens = maxTokens
    options.backend = backend
    options.sampling = sampling
    options.contextLength = contextLength
    options.parseSpecial = parseSpecial
    options.renderSpecial = renderSpecial
    options.usesCache = usesCache
    options.traceMoE = traceMoE
    do {
        // The text is written as it is produced, so a long generation shows its progress.
        let report = try runGenerate(path: path, options: options) { text in
            FileHandle.standardOutput.write(Data(text.utf8))
        }
        if isatty(STDOUT_FILENO) != 0 { FileHandle.standardOutput.write(Data("\n".utf8)) }
        FileHandle.standardError.write(Data(report.utf8))
    } catch {
        fail("\(error)")
    }

case "serve":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var options = ServeOptions()
    while let argument = reader.next() {
        switch argument {
        case "--host": options.host = reader.value(for: argument)
        case "--port":
            let value = reader.integer(for: argument)
            guard let port = UInt16(exactly: value) else { fail("--port must be between 0 and 65535.") }
            options.port = port
        case "--api-key": options.apiKey = reader.value(for: argument)
        case "--model-name": options.modelName = reader.value(for: argument)
        case "--preset":
            let name = reader.value(for: argument)
            guard let preset = ChatPreset(rawValue: name) else {
                fail("--preset must be one of \(ChatPreset.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.preset = preset
        case "--backend":
            let name = reader.value(for: argument)
            guard let kind = BackendKind(rawValue: name) else {
                fail("--backend must be one of \(BackendKind.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.backend = kind
        case "--ctx": options.contextLength = reader.integer(for: argument)
        case "--slots": options.slots = reader.integer(for: argument)
        case "--batch-tokens": options.batchTokens = reader.integer(for: argument)
        case "--prefill-chunk": options.prefillChunk = reader.integer(for: argument)
        case "--temp": options.sampling.temperature = reader.number(for: argument)
        case "--top-k":
            let value = reader.integer(for: argument); options.sampling.topK = value == 0 ? nil : value
        case "--top-p": options.sampling.topP = reader.number(for: argument)
        case "--max-tokens": options.maxTokens = reader.integer(for: argument)
        case "--max-body": options.maximumBody = reader.integer(for: argument)
        case "--log-bodies": options.logBodies = true
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for serve. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("serve takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("serve needs a GGUF file: swiftinfer serve FILE") }
    do {
        let engine = try EngineHost(path: path, backend: options.backend, contextLength: options.contextLength,
                                    preset: options.preset, modelName: options.modelName, defaultMaxTokens: options.maxTokens,
                                    slots: options.slots, batchTokens: options.batchTokens, prefillChunk: options.prefillChunk)
        try Server(engine: engine, options: options).run()
    } catch {
        fail("\(error)")
    }

case "chat":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var options = ChatOptions()
    while let argument = reader.next() {
        switch argument {
        case "--preset":
            let name = reader.value(for: argument)
            guard let preset = ChatPreset(rawValue: name) else {
                fail("--preset must be one of \(ChatPreset.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.preset = preset
        case "--max-tokens": options.maxTokens = reader.integer(for: argument)
        case "--temp": options.sampling.temperature = reader.number(for: argument)
        case "--top-k":
            let value = reader.integer(for: argument)
            options.sampling.topK = value == 0 ? nil : value
        case "--top-p": options.sampling.topP = reader.number(for: argument)
        case "--seed":
            let text = reader.value(for: argument)
            guard let seed = UInt64(text) else { fail("--seed needs a non-negative whole number, but got '\(text)'.") }
            options.sampling.seed = seed
        case "--ctx": options.contextLength = reader.integer(for: argument)
        case "--no-kv-cache": options.usesCache = false
        case "--backend":
            let name = reader.value(for: argument)
            guard let kind = BackendKind(rawValue: name) else {
                fail("--backend must be one of \(BackendKind.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.backend = kind
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for chat. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("chat takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("chat needs a GGUF file: swiftinfer chat FILE") }
    do {
        _ = try runChat(
            path: path, options: options,
            readLine: { readLine(strippingNewline: true) },
            emit: { FileHandle.standardOutput.write(Data($0.utf8)) },
            report: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        fail("\(error)")
    }

case "repl":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var options = ReplOptions()
    while let argument = reader.next() {
        switch argument {
        case "--preset":
            let name = reader.value(for: argument)
            guard let preset = ChatPreset(rawValue: name) else {
                fail("--preset must be one of \(ChatPreset.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.preset = preset
        case "--max-tokens": options.maxTokens = reader.integer(for: argument)
        case "--temp": options.sampling.temperature = reader.number(for: argument)
        case "--top-k":
            let value = reader.integer(for: argument)
            options.sampling.topK = value == 0 ? nil : value
        case "--top-p": options.sampling.topP = reader.number(for: argument)
        case "--seed":
            let text = reader.value(for: argument)
            guard let seed = UInt64(text) else { fail("--seed needs a non-negative whole number, but got '\(text)'.") }
            options.sampling.seed = seed
        case "--ctx": options.contextLength = reader.integer(for: argument)
        case "--no-kv-cache": options.usesCache = false
        case "--system": options.system = reader.value(for: argument)
        case "--backend":
            let name = reader.value(for: argument)
            guard let kind = BackendKind(rawValue: name) else {
                fail("--backend must be one of \(BackendKind.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.backend = kind
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for repl. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("repl takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("repl needs a GGUF file: swiftinfer repl FILE") }
    let interactive = isatty(STDIN_FILENO) != 0
    do {
        _ = try runRepl(
            path: path, options: options,
            readLine: { readLine(strippingNewline: true) },
            emit: { FileHandle.standardOutput.write(Data($0.utf8)) },
            prompt: { marker in
                if interactive { FileHandle.standardError.write(Data(marker.utf8)) }
            },
            report: { FileHandle.standardError.write(Data(($0 + "\n").utf8)) })
    } catch {
        fail("\(error)")
    }

case "check":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var tokens = 8
    var prompt = "Once upon a time"
    while let argument = reader.next() {
        switch argument {
        case "--tokens": tokens = reader.integer(for: argument)
        case "--prompt": prompt = reader.value(for: argument)
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for check. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("check takes at most one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard tokens >= 1 else { fail("--tokens must be at least 1.") }
    do {
        let outcome = try checkReport(modelPath: path, prompt: prompt, maxTokens: tokens)
        print(outcome.text, terminator: "")
        if !outcome.passed { exit(1) }
    } catch {
        fail("\(error)")
    }

case "bench":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var path: String?
    var options = BenchOptions()
    var ablation = AblationOptions()
    var runAblationReport = false
    var batch = BatchBenchOptions()
    var runBatchReport = false
    while let argument = reader.next() {
        switch argument {
        case "--prompt":
            let value = reader.value(for: argument)
            options.prompt = value
            ablation.prompt = value
            batch.prompt = value
        case "--tokens":
            let value = reader.integer(for: argument)
            options.decodeTokens = value
            ablation.sizes = [value]
            batch.decodeTokens = value
        case "--ctx":
            let value = reader.integer(for: argument)
            options.contextLength = value
            batch.contextLength = value
        case "--batch":
            let text = reader.value(for: argument)
            let sizes = text.split(separator: ",").map { Int($0) ?? -1 }
            guard !sizes.isEmpty, sizes.allSatisfy({ $0 >= 1 }) else {
                fail("--batch wants batch sizes of 1 or more separated by commas, but got '\(text)'.")
            }
            batch.batchSizes = sizes
            runBatchReport = true
        case "--prefill-tokens": batch.prefillTokens = reader.integer(for: argument)
        case "--kv-layout":
            let name = reader.value(for: argument)
            guard let style = KVLayoutStyle(rawValue: name) else {
                fail("--kv-layout must be one of \(KVLayoutStyle.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.layoutStyle = style
            ablation.layoutStyle = style
        case "--ablation": runAblationReport = true
        case "--ablation-sizes":
            let text = reader.value(for: argument)
            let sizes = text.split(separator: ",").map { Int($0) ?? -1 }
            guard sizes.allSatisfy({ $0 >= 1 }) else {
                fail("--ablation-sizes wants whole numbers separated by commas, but got '\(text)'.")
            }
            ablation.sizes = sizes
            runAblationReport = true
        case "--backend":
            let name = reader.value(for: argument)
            guard let kind = BackendKind(rawValue: name) else {
                fail("--backend must be one of \(BackendKind.allCases.map(\.rawValue).joined(separator: ", ")), but got '\(name)'.")
            }
            options.backend = kind
            ablation.backend = kind
            batch.backend = kind
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for bench. Run 'swiftinfer help'.")
        default:
            if path != nil { fail("bench takes one file, but got '\(path!)' and '\(argument)'.") }
            path = argument
        }
    }
    guard let path else { fail("bench needs a GGUF file: swiftinfer bench FILE") }
    if runBatchReport && runAblationReport { fail("--batch and --ablation are two different reports: give one of them.") }
    do {
        if runBatchReport {
            print(try runBatchBench(path: path, options: batch), terminator: "")
        } else {
            print(try runAblationReport ? runAblation(path: path, options: ablation) : runBench(path: path, options: options), terminator: "")
        }
    } catch {
        fail("\(error)")
    }

case "shader-source":
    if arguments.count > 1 { fail("shader-source takes no arguments.") }
    do {
        print(try MetalContext.bundledShaderSource(), terminator: "")
    } catch {
        fail("\(error)")
    }

case "roofline":
    var reader = ArgumentReader(Array(arguments.dropFirst()))
    var options = RooflineOptions()
    while let argument = reader.next() {
        switch argument {
        case "--rows": options.rows = reader.integer(for: argument)
        case "--columns": options.columns = reader.integer(for: argument)
        case "--repetitions": options.repetitions = reader.integer(for: argument)
        case "--format":
            let name = reader.value(for: argument)
            guard let type = GGMLType.allCases.first(where: { $0.name.lowercased() == name.lowercased() }) else {
                fail("--format must be a GGML type name such as q8_0 or q4_0, but got '\(name)'.")
            }
            options.format = type
        case _ where argument.hasPrefix("--"): fail("unknown option '\(argument)' for roofline. Run 'swiftinfer help'.")
        default: fail("roofline takes no positional arguments, but got '\(argument)'.")
        }
    }
    do { print(try runRoofline(options: options), terminator: "") } catch { fail("\(error)") }

case "metal-info":
    let options = Set(arguments.dropFirst())
    if let unknown = options.subtracting(["--quick"]).first {
        fail("unknown option '\(unknown)' for metal-info. Run 'swiftinfer help'.")
    }
    do {
        print(try metalInfoReport(quick: options.contains("--quick")), terminator: "")
    } catch {
        fail("\(error)")
    }

default:
    fail("unknown command '\(arguments[0])'. Run 'swiftinfer help'.")
}
