// M0 tests: the toolchain claims of plan section 4.1, kept as regression tests.
// They use the real GPU, so they also prove that runtime shader compilation works on this machine.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M0 · Metal toolchain")
struct MetalContextTests {
    @Test("bundled shaders compile at runtime and expose the probe kernels")
    func shadersCompileAtRuntime() throws {
        let context = try MetalContext()
        let names = Set(context.library.functionNames)
        #expect(names.isSuperset(of: ["add_one", "read_xor", "bump"]))
        #expect(context.compileSeconds > 0)
    }

    @Test("add_one computes y = x + 1 on the GPU")
    func addOneRunsOnGPU() throws {
        let context = try MetalContext()
        #expect(try context.addOne([1, 2, 3]) == [2, 3, 4])
        #expect(try context.addOne([]) == [])
        // More elements than one threadgroup, with a ragged tail, to exercise dispatchThreads.
        let input = (0..<1000).map { Float($0) }
        #expect(try context.addOne(input) == input.map { $0 + 1 })
    }

    @Test("the bandwidth kernel reads every word exactly once")
    func bandwidthKernelMatchesCPU() throws {
        let context = try MetalContext()
        let bytes = 4 << 20
        let buffer = try context.makeBuffer(length: bytes)
        let expected = context.fillTestPattern(buffer, byteCount: bytes)
        // An all-zero answer would let a kernel that reads nothing pass, so the pattern must never XOR to zero.
        #expect(expected != 0)
        #expect(context.cpuXor(of: buffer, byteCount: bytes) == expected)
        // Different thread counts change which thread reads which word, never the XOR of all of them.
        for threads in [1 << 10, 1 << 16, 1 << 20] {
            #expect(try context.gpuXor(of: buffer, byteCount: bytes, threads: threads).value == expected)
        }
        // Flipping one bit anywhere must change the answer: the kernel really reads that word.
        buffer.contents().bindMemory(to: UInt32.self, capacity: bytes / 4)[bytes / 4 - 1] ^= 1
        #expect(try context.gpuXor(of: buffer, byteCount: bytes).value == expected ^ 1)
    }

    @Test("dependent dispatches in one serial encoder see each other's writes")
    func dispatchesAreOrdered() throws {
        let context = try MetalContext()
        let result = try context.measureDispatchCost(dispatches: 500, runs: 2)
        #expect(result.verified)
        #expect(result.gpuMicroseconds > 0)
    }

    @Test("a quick bandwidth measurement runs and verifies")
    func bandwidthMeasurementVerifies() throws {
        let result = try MetalContext().measureBandwidth(bytes: 16 << 20, runs: 2)
        #expect(result.verified)
        #expect(result.bestGBps > 0)
    }

    @Test("a shader error is a typed error that names the file and line")
    func compileErrorIsTyped() {
        let broken = "#line 1 \"Broken.metal\"\n#include <metal_stdlib>\nkernel void k( { }\n"
        do {
            _ = try MetalContext(source: broken)
            Issue.record("expected a compile error")
        } catch let error as MetalError {
            guard case .compileFailed(let log) = error else {
                Issue.record("wrong error case: \(error)")
                return
            }
            #expect(log.contains("Broken.metal"))
        } catch {
            Issue.record("untyped error: \(error)")
        }
    }

    @Test("a missing kernel is a typed error")
    func missingFunctionIsTyped() throws {
        let context = try MetalContext()
        #expect(throws: MetalError.self) { try context.pipeline("no_such_kernel") }
    }

    @Test("a pipeline built with a function constant is cached per value, and a missing kernel is still the typed error")
    func constantPipelines() throws {
        let context = try MetalContext()
        let one = try context.pipeline("gemv_q8_0_batch", constant: 1)
        let two = try context.pipeline("gemv_q8_0_batch", constant: 2)
        let repeatOne = try context.pipeline("gemv_q8_0_batch", constant: 1)
        let plain = try context.pipeline("gemv_q8_0_batch")
        #expect(one !== two, "two values of the constant are two pipelines")
        #expect(repeatOne === one, "one value is built once")
        #expect(plain !== one, "the pipeline without a constant is its own")
        let error = #expect(throws: MetalError.self) { try context.pipeline("no_such_kernel", constant: 1) }
        guard case .functionMissing(let name)? = error else {
            Issue.record("wrong error: \(String(describing: error))")
            return
        }
        #expect(name == "no_such_kernel")
    }

    @Test("the device report matches what the plan recorded")
    func deviceReportIsSane() throws {
        let report = try MetalContext().deviceReport()
        #expect(report.unifiedMemory)
        #expect(report.simdWidth == 32)
        #expect(report.maxThreadgroupMemoryBytes >= 32 * 1024)
        #expect(report.pageSizeBytes == 16 * 1024)
    }
}
