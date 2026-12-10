// The text behind `swiftinfer check`: parity of the Metal kernels, and optionally of a whole model, with the CPU oracle.
//
// Course: P042. Plan verification layers 4 and 5. The kernel half needs no model file: it runs every kernel on random data. With a
// model file it also runs the first tokens of a prompt through both backends and compares every named intermediate in order,
// which is how a wrong kernel is found inside a model (it names the first capture that is out of tolerance).

import Foundation

public struct CheckOutcome: Sendable {
    public let text: String
    public let passed: Bool
}

/// - Parameters:
///   - modelPath: a GGUF file to compare the two backends on, or nil for the kernel checks alone.
///   - prompt: the text whose tokens are run through the model.
///   - maxTokens: how many of the prompt's tokens to compare (the CPU side is slow).
///   - kernelTolerance: what a kernel may differ from its CPU function by. The tests make it zero to see a failing report.
///   - modelTolerance: what a capture of the whole model may differ by. The tests make it zero for the same reason.
public func checkReport(
    modelPath: String? = nil, prompt: String = "Once upon a time", maxTokens: Int = 8,
    kernelTolerance: CaptureTolerance = .standard, modelTolerance: CaptureTolerance = modelParityTolerance
) throws -> CheckOutcome {
    let context = try MetalContext()
    let parity = try KernelParity(context: context, tolerance: kernelTolerance)
    let results = try parity.standardSuite()

    func fixed(_ value: Double, _ digits: Int) -> String { String(format: "%.\(digits)f", value) }
    var lines: [String] = []
    let tolerance = parity.tolerance
    lines.append("Kernels on \(context.device.name), against the CPU functions, on random data")
    lines.append("  a result passes when every element is within \(tolerance.absolute) + \(tolerance.relative) * |expected| of the CPU value")
    lines.append("")
    let kernelWidth = results.map(\.kernel.count).max() ?? 0
    let shapeWidth = min(76, results.map(\.shape.count).max() ?? 0)
    lines.append("  " + "kernel".padding(toLength: kernelWidth, withPad: " ", startingAt: 0) + "  "
                 + "shape".padding(toLength: shapeWidth, withPad: " ", startingAt: 0) + "  max error   allowance used  cosine")
    for result in results {
        let difference = result.difference
        lines.append("  " + result.kernel.padding(toLength: kernelWidth, withPad: " ", startingAt: 0) + "  "
                     + result.shape.padding(toLength: shapeWidth, withPad: " ", startingAt: 0) + "  "
                     + String(format: "%-11.3g", difference.maxAbsoluteError) + "  "
                     + String(format: "%-14.3f", difference.worstRatio) + "  "
                     + fixed(difference.cosine, 7) + (result.passed ? "" : "  FAIL"))
    }
    let failed = results.filter { !$0.passed }
    lines.append("")
    lines.append(failed.isEmpty ? "all \(results.count) kernel checks pass"
                                : "\(failed.count) of \(results.count) kernel checks FAIL: \(failed.map(\.kernel).joined(separator: ", "))")
    var passed = failed.isEmpty

    if let modelPath {
        let file = try GGUFFile(path: modelPath)
        let weights = try ModelWeights(file: file)
        let tokenizer = try Tokenizer(file: file)
        let tokens = Array(try tokenizer.encode(prompt, addSpecial: true, parseSpecial: true).prefix(max(maxTokens, 1)))
        let report = try compareMetalWithCPU(weights: weights, tokens: tokens, tolerance: modelTolerance, context: context)
        lines.append("")
        lines.append("Model \(URL(fileURLWithPath: modelPath).lastPathComponent): \(tokens.count) positions through the CPU model and the Metal model")
        lines.append("  tolerance per element: \(modelTolerance.absolute) + \(modelTolerance.relative) * |expected| + \(modelTolerance.vectorRelative) * (largest |expected| of the vector)")
        lines.append("  " + report.summary)
        passed = passed && report.isWithinTolerance
    }
    return CheckOutcome(text: lines.joined(separator: "\n") + "\n", passed: passed)
}
