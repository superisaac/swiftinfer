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
  swiftinfer generate FILE --prompt TEXT [--max-tokens N] [--backend cpu] [--temp T] [--top-k K] [--top-p P]
                      [--seed S] [--ctx N] [--no-parse-special] [--special]
                                    Continue TEXT with the model in FILE. The generated text goes to standard output and a
                                    report (cache size, prefill and decode speed, why it stopped) to standard error.
                                    --max-tokens N   stop after N new tokens (default 64)
                                    --temp T         0 is greedy (the default); above 0, sample at temperature T
                                    --top-k K, --top-p P   keep only the K likeliest tokens / the likeliest tokens that add up to P
                                    --seed S         makes sampling repeatable (default 0)
                                    --ctx N          context size in tokens (default: the prompt plus --max-tokens)
                                    --no-parse-special   treat <|im_start|> and friends in TEXT as ordinary text
                                    --special        write control tokens into the output
                                    --backend        only cpu exists so far: the readable reference, which is slow
  swiftinfer metal-info [--quick]   GPU limits, runtime shader compile, memory bandwidth, dispatch cost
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
