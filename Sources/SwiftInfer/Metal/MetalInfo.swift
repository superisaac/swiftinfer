// The text behind `swiftinfer metal-info`: device limits, runtime shader compilation, bandwidth, dispatch cost.
//
// Every figure here was first measured by a throwaway probe (plan section 4.1). This is that probe,
// kept as a supported command so the evidence can be re-checked on any machine.

import Foundation
import Metal

public struct DeviceReport: Sendable {
    public var name: String
    public var unifiedMemory: Bool
    public var recommendedMaxWorkingSetMiB: Int
    public var maxBufferLengthMiB: Int
    public var maxThreadgroupMemoryBytes: Int
    public var maxThreadsPerThreadgroup: Int
    public var simdWidth: Int
    public var pageSizeBytes: Int
}

extension MetalContext {
    public func deviceReport() throws -> DeviceReport {
        DeviceReport(
            name: device.name,
            unifiedMemory: device.hasUnifiedMemory,
            recommendedMaxWorkingSetMiB: Int(device.recommendedMaxWorkingSetSize >> 20),
            maxBufferLengthMiB: device.maxBufferLength >> 20,
            maxThreadgroupMemoryBytes: device.maxThreadgroupMemoryLength,
            maxThreadsPerThreadgroup: device.maxThreadsPerThreadgroup.width,
            simdWidth: try pipeline("add_one").threadExecutionWidth,
            pageSizeBytes: Int(getpagesize())
        )
    }
}

/// Builds the full `metal-info` report. `quick` streams 128 MiB instead of 1 GiB.
public func metalInfoReport(quick: Bool = false) throws -> String {
    let context = try MetalContext()
    let pipelineSeconds = try context.buildAllPipelines()
    // Metal caches compiled libraries by source text, so a second run of the same shaders is nearly free.
    // A unique comment changes the text, which forces the front-end compile again: the cost after a shader edit.
    // It does not reproduce the very first compile of a fresh process, which also starts Metal's compiler
    // service (measured once at about 440 ms in M0), and the GPU binaries of identical kernels stay cached.
    let unseen = try MetalContext(source: MetalContext.bundledShaderSource() + "\n// unseen-source nonce \(UUID().uuidString)\n")
    let unseenPipelineSeconds = try unseen.buildAllPipelines()
    let device = try context.deviceReport()
    let smoke = try context.addOne([1, 2, 3])
    let bandwidth = try context.measureBandwidth(bytes: quick ? 128 << 20 : 1 << 30, runs: 5)
    let dispatch = try context.measureDispatchCost(dispatches: 1000, runs: 5)
    let kernels = context.library.functionNames.sorted()

    func grouped(_ value: Int) -> String {
        let digits = String(value)
        var out = ""
        for (offset, character) in digits.reversed().enumerated() {
            if offset > 0 && offset % 3 == 0 { out.append(",") }
            out.append(character)
        }
        return String(out.reversed())
    }
    func yesNo(_ value: Bool) -> String { value ? "yes" : "NO" }
    func fixed(_ value: Double, _ digits: Int = 1) -> String { String(format: "%.\(digits)f", value) }

    let size = bandwidth.bytes >= 1 << 30 ? "\(bandwidth.bytes >> 30) GiB" : "\(bandwidth.bytes >> 20) MiB"
    return """
    Device
      name                     \(device.name)
      unified memory           \(yesNo(device.unifiedMemory))
      recommended working set  \(grouped(device.recommendedMaxWorkingSetMiB)) MiB
      max buffer length        \(grouped(device.maxBufferLengthMiB)) MiB
      max threadgroup memory   \(grouped(device.maxThreadgroupMemoryBytes)) B
      max threads/threadgroup  \(grouped(device.maxThreadsPerThreadgroup))
      SIMD width               \(device.simdWidth)
      page size                \(grouped(device.pageSizeBytes)) B

    Runtime shader compile (\(kernels.count) kernels: \(kernels.joined(separator: ", ")))
      this process   library \(fixed(context.compileSeconds * 1000, 0)) ms, pipelines \(fixed(pipelineSeconds * 1000, 0)) ms
      unseen source  library \(fixed(unseen.compileSeconds * 1000, 0)) ms, pipelines \(fixed(unseenPipelineSeconds * 1000, 0)) ms
      add_one([1, 2, 3]) = \(smoke.map { String(Int($0)) }.joined(separator: ", "))  (expected 2, 3, 4)

    Memory bandwidth (\(size) streaming read, \(bandwidth.runs) runs)
      best \(fixed(bandwidth.bestGBps, 0)) GB/s, mean \(fixed(bandwidth.meanGBps, 0)) GB/s; GPU result matches CPU: \(yesNo(bandwidth.verified))

    Dispatch cost (\(grouped(dispatch.dispatches)) dependent dispatches, one encoder, best of \(dispatch.runs))
      \(fixed(dispatch.gpuMicroseconds)) us GPU, \(fixed(dispatch.wallMicroseconds)) us wall, \(fixed(dispatch.encodeMicroseconds)) us encode, each; counter check: \(yesNo(dispatch.verified))

    """
}
