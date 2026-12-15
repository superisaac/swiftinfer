// MetalContext: the GPU, its command queue, and the shader library compiled at runtime.
//
// Course: P000 (setup) and P001 (the first kernel). The course compiles shaders offline; this machine has no
// offline Metal compiler (plan section 4.1), so we ship the .metal files as plain-text resources and compile
// them with `makeLibrary(source:)` at startup. That is also simpler to read: shader text is just a string.

import Foundation
import Metal

/// Everything that can go wrong while talking to the GPU, with a message a person can act on.
public enum MetalError: Error, CustomStringConvertible {
    case noDevice
    case shaderResourceMissing(String)
    case compileFailed(String)
    case functionMissing(String)
    case pipelineFailed(function: String, reason: String)
    case allocationFailed(bytes: Int)
    case invalidArgument(String)
    case commandFailed(String)
    /// The request is valid, but this build cannot do it on the GPU yet (a weight format with no kernel, a context that is too long).
    case unsupported(String)

    public var description: String {
        switch self {
        case .noDevice:
            return "no Metal device found; swiftinfer needs an Apple Silicon Mac"
        case .shaderResourceMissing(let name):
            return "shader resource '\(name)' is missing from the SwiftInfer bundle"
        case .compileFailed(let log):
            return "Metal shader compilation failed:\n\(log)"
        case .functionMissing(let name):
            return "the shader library has no function named '\(name)'"
        case .pipelineFailed(let function, let reason):
            return "could not build a compute pipeline for '\(function)': \(reason)"
        case .allocationFailed(let bytes):
            return "could not allocate a GPU buffer of \(bytes) bytes"
        case .invalidArgument(let reason):
            return "invalid argument: \(reason)"
        case .commandFailed(let reason):
            return "GPU command failed: \(reason)"
        case .unsupported(let reason):
            return "not supported on the GPU: \(reason)"
        }
    }
}

/// Timing of one command buffer. GPU time comes from the GPU's own clock; wall time includes the CPU round trip.
public struct GPUTiming: Sendable {
    public var gpuSeconds: Double
    public var wallSeconds: Double
    public var encodeSeconds: Double
}

public final class MetalContext {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let library: MTLLibrary
    /// How long `makeLibrary(source:)` took. Reported by `metal-info` (plan risk R6).
    public let compileSeconds: Double

    private var pipelineCache: [String: MTLComputePipelineState] = [:]

    /// How many command buffers this context has committed. A decode step must commit exactly one (plan D4), and the tests read this.
    public internal(set) var commandBuffersCommitted = 0

    /// Builds a context from the shaders bundled with the library.
    public convenience init() throws {
        try self.init(source: MetalContext.bundledShaderSource())
    }

    /// Builds a context from explicit shader text. Tests use this to check that compile errors are typed.
    public init(source: String) throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw MetalError.commandFailed("could not create a command queue") }
        self.device = device
        self.queue = queue

        let options = MTLCompileOptions()
        // Safe math while kernels are being checked against the CPU oracle; fast math is a measured experiment later.
        options.mathMode = .safe
        options.languageVersion = .version3_2
        let start = DispatchTime.now().uptimeNanoseconds
        do {
            self.library = try device.makeLibrary(source: source, options: options)
        } catch {
            throw MetalError.compileFailed("\(error)")
        }
        self.compileSeconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    }

    /// Concatenates every `.metal` resource into one source string. `Common.metal` goes first because the
    /// other files rely on its includes; the rest are sorted by name so the result is deterministic.
    /// A `#line` directive before each file makes compiler messages name the real file.
    public static func bundledShaderSource() throws -> String {
        guard let directory = Bundle.module.url(forResource: "Shaders", withExtension: nil) else {
            throw MetalError.shaderResourceMissing("Shaders")
        }
        let files = try FileManager.default
            .contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "metal" }
            .sorted { a, b in
                let (x, y) = (a.lastPathComponent, b.lastPathComponent)
                if x == "Common.metal" { return y != "Common.metal" }
                if y == "Common.metal" { return false }
                return x < y
            }
        return try files.map { file in
            "#line 1 \"\(file.lastPathComponent)\"\n" + (try String(contentsOf: file, encoding: .utf8))
        }.joined(separator: "\n")
    }

    /// A compute pipeline for the named kernel, built once and cached. A kernel that reads a function constant is built with none set,
    /// which is what its default means (`GEMV_TILE` in Common.metal): Metal refuses to build a pipeline from such a kernel unless it
    /// is made through `makeFunction(name:constantValues:)`, even when the set of values is empty.
    public func pipeline(_ name: String) throws -> MTLComputePipelineState {
        try buildPipeline(name, constant: nil)
    }

    /// A compute pipeline for the named kernel with its function constant 0 (a `uint`) set to `value`, built once per name and value.
    /// The compiler sees the value as a number and specializes the kernel for it: `GEMV_TILE` in Common.metal is the one use so far.
    /// A kernel that does not read constant 0 is built as `pipeline(_:)` builds it.
    public func pipeline(_ name: String, constant value: UInt32) throws -> MTLComputePipelineState {
        try buildPipeline(name, constant: value)
    }

    private func buildPipeline(_ name: String, constant: UInt32?) throws -> MTLComputePipelineState {
        let key = constant.map { "\(name)#\($0)" } ?? name
        if let cached = pipelineCache[key] { return cached }
        guard library.functionNames.contains(name) else { throw MetalError.functionMissing(name) }
        let values = MTLFunctionConstantValues()
        if var argument = constant { values.setConstantValue(&argument, type: .uint, index: 0) }
        let label = constant.map { "\(name) (constant \($0))" } ?? name
        do {
            let function = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try device.makeComputePipelineState(function: function)
            pipelineCache[key] = pipeline
            return pipeline
        } catch {
            throw MetalError.pipelineFailed(function: label, reason: "\(error)")
        }
    }

    /// Builds a pipeline for every kernel in the library and returns how long that took. Creating a pipeline is
    /// where Metal turns the compiled shader into GPU machine code, so it is part of the startup cost (plan risk R6).
    @discardableResult
    public func buildAllPipelines() throws -> Double {
        let start = DispatchTime.now().uptimeNanoseconds
        for name in library.functionNames { _ = try pipeline(name) }
        return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    }

    /// A shared (CPU and GPU visible) buffer. On Apple Silicon this is plain unified memory, no copy needed.
    public func makeBuffer(length: Int) throws -> MTLBuffer {
        guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw MetalError.allocationFailed(bytes: length)
        }
        return buffer
    }

    /// Encodes work with `encode`, commits it as one command buffer, waits, and reports the timing.
    /// The encoder uses the default serial dispatch type: each dispatch sees the previous one's results.
    @discardableResult
    public func execute(_ encode: (MTLComputeCommandEncoder) throws -> Void) throws -> GPUTiming {
        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalError.commandFailed("could not create a command buffer")
        }
        let encodeStart = DispatchTime.now().uptimeNanoseconds
        try encode(encoder)
        encoder.endEncoding()
        let commitTime = DispatchTime.now().uptimeNanoseconds
        commandBuffer.commit()
        commandBuffersCommitted += 1
        commandBuffer.waitUntilCompleted()
        let doneTime = DispatchTime.now().uptimeNanoseconds
        guard commandBuffer.status == .completed else {
            let reason = commandBuffer.error.map { "\($0)" } ?? "status \(commandBuffer.status.rawValue)"
            throw MetalError.commandFailed(reason)
        }
        return GPUTiming(
            gpuSeconds: commandBuffer.gpuEndTime - commandBuffer.gpuStartTime,
            wallSeconds: Double(doneTime - commitTime) / 1e9,
            encodeSeconds: Double(commitTime - encodeStart) / 1e9
        )
    }
}
