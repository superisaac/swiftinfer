// swiftinfer: the command-line entry point.
// Arguments are parsed by hand (plan decision D1): a few lines per command are easier to read than a framework.

import Foundation
import SwiftInfer

let usage = """
swiftinfer: an educational LLM inference engine in Swift and Metal

Usage:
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
