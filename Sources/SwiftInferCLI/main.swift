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
