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
  swiftinfer metal-info [--quick]   GPU limits, runtime shader compile, memory bandwidth, dispatch cost
  swiftinfer help                   Show this text

Run release builds (swift run -c release swiftinfer ...) when you care about the numbers.

"""

/// Prints `error: ...` to standard error and exits with status 1.
func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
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
