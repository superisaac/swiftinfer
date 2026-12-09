// Probes that measure the machine: a correctness smoke test, memory bandwidth, and dispatch cost.
//
// Course: P001 (first kernel, dot product) and P006 (roofline measurement).
// `swiftinfer metal-info` prints these numbers; the plan's performance model (section 10) divides bytes per
// token by the bandwidth measured here, so this is where every later throughput claim starts.

import Foundation
import Metal

public struct BandwidthResult: Sendable {
    public var bytes: Int
    public var runs: Int
    public var bestGBps: Double
    public var meanGBps: Double
    /// True when the GPU's XOR of the whole buffer equals the CPU's. A kernel that skipped memory would be fast and wrong.
    public var verified: Bool
}

public struct DispatchCostResult: Sendable {
    public var dispatches: Int
    public var runs: Int
    /// Best run, per dispatch, in microseconds.
    public var gpuMicroseconds: Double
    public var wallMicroseconds: Double
    public var encodeMicroseconds: Double
    /// True when the counter equals the dispatch count, proving each dispatch saw the previous one's write.
    public var verified: Bool
}

extension MetalContext {
    /// `y = x + 1` on the GPU: the smallest end-to-end check of shader compile, buffers and dispatch.
    public func addOne(_ input: [Float]) throws -> [Float] {
        if input.isEmpty { return [] }
        let pipeline = try pipeline("add_one")
        let bytes = input.count * MemoryLayout<Float>.stride
        let x = try makeBuffer(length: bytes)
        let y = try makeBuffer(length: bytes)
        x.write(input)
        try execute { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(x, offset: 0, index: 0)
            encoder.setBuffer(y, offset: 0, index: 1)
            encoder.dispatchThreads(
                MTLSize(width: input.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(input.count, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1)
            )
        }
        return y.read(Float.self, count: input.count)
    }

    /// XOR of every 32-bit word in `buffer[0..<byteCount]`, folded on the GPU into `threads` partial results.
    public func gpuXor(of buffer: MTLBuffer, byteCount: Int, threads: Int = 1 << 20) throws -> (value: UInt32, timing: GPUTiming) {
        guard byteCount > 0, byteCount % 16 == 0, byteCount <= buffer.length, byteCount / 16 <= Int(UInt32.max) else {
            throw MetalError.invalidArgument("byteCount must be a positive multiple of 16 that fits the buffer")
        }
        let pipeline = try pipeline("read_xor")
        let partial = try makeBuffer(length: threads * MemoryLayout<UInt32>.stride)
        var count = UInt32(byteCount / 16)
        let timing = try execute { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(partial, offset: 0, index: 1)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.size, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: threads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, pipeline.maxTotalThreadsPerThreadgroup), height: 1, depth: 1)
            )
        }
        let value = partial.read(UInt32.self, count: threads).reduce(0, ^)
        return (value, timing)
    }

    /// The CPU's answer to `gpuXor`, used as the oracle. Works on 64-bit words, then folds the halves together.
    public func cpuXor(of buffer: MTLBuffer, byteCount: Int) -> UInt32 {
        precondition(byteCount % 8 == 0 && byteCount <= buffer.length)
        let words = buffer.contents().bindMemory(to: UInt64.self, capacity: byteCount / 8)
        var accumulator: UInt64 = 0
        for word in UnsafeBufferPointer(start: words, count: byteCount / 8) { accumulator ^= word }
        return UInt32(truncatingIfNeeded: accumulator ^ (accumulator >> 32))
    }

    /// Fills the buffer with page-sized blocks that all differ, and returns the XOR of the whole buffer.
    ///
    /// The returned value is guaranteed non-zero. That matters: a kernel that read nothing and wrote zeros must
    /// not be able to pass the check by matching an all-zero answer. (A first version did not guarantee it: with
    /// an even number of blocks the repeated pattern cancels, and the XOR of the block indices 0..<2^k is also
    /// zero, so the whole buffer XORed to 0. A test caught that.) Built from one `memcpy` per page, so it stays
    /// fast even in a debug build.
    @discardableResult
    func fillTestPattern(_ buffer: MTLBuffer, byteCount: Int) -> UInt32 {
        let blockBytes = 16 * 1024
        var block = [UInt32](repeating: 0, count: blockBytes / 4)
        for i in block.indices { block[i] = UInt32(truncatingIfNeeded: i &* 2_654_435_761 &+ 12_345) }
        let base = buffer.contents()
        var offset = 0
        var index: UInt32 = 0
        while offset + blockBytes <= byteCount {
            block.withUnsafeBytes { base.advanced(by: offset).copyMemory(from: $0.baseAddress!, byteCount: blockBytes) }
            base.advanced(by: offset).bindMemory(to: UInt32.self, capacity: 1).pointee ^= index
            offset += blockBytes
            index &+= 1
        }
        let xor = cpuXor(of: buffer, byteCount: byteCount)
        if xor != 0 { return xor }
        base.advanced(by: byteCount - 4).bindMemory(to: UInt32.self, capacity: 1).pointee ^= 1
        return 1
    }

    /// Streams `bytes` of memory through the GPU `runs` times and reports GB/s (decimal, as Apple quotes it).
    public func measureBandwidth(bytes: Int = 1 << 30, runs: Int = 5) throws -> BandwidthResult {
        guard bytes >= 1 << 20, bytes % (16 * 1024) == 0, runs > 0 else {
            throw MetalError.invalidArgument("bandwidth needs at least 1 MiB in whole 16 KiB pages and at least one run")
        }
        let buffer = try makeBuffer(length: bytes)
        let expected = fillTestPattern(buffer, byteCount: bytes)
        _ = try gpuXor(of: buffer, byteCount: bytes)           // warm-up: pipeline and page tables
        var rates: [Double] = []
        var verified = true
        for _ in 0..<runs {
            let (value, timing) = try gpuXor(of: buffer, byteCount: bytes)
            verified = verified && value == expected
            rates.append(Double(bytes) / timing.gpuSeconds / 1e9)
        }
        return BandwidthResult(bytes: bytes, runs: runs, bestGBps: rates.max() ?? 0,
                               meanGBps: rates.reduce(0, +) / Double(rates.count), verified: verified)
    }

    /// Dispatches a one-thread kernel `dispatches` times inside one serial encoder. The per-dispatch time is the
    /// price of splitting work into many small kernels, which a decoder does about 400 times per token.
    public func measureDispatchCost(dispatches: Int = 1000, runs: Int = 5) throws -> DispatchCostResult {
        guard dispatches > 0, runs > 0 else { throw MetalError.invalidArgument("dispatches and runs must be positive") }
        let pipeline = try pipeline("bump")
        let counter = try makeBuffer(length: MemoryLayout<UInt32>.stride)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        var best = GPUTiming(gpuSeconds: .infinity, wallSeconds: .infinity, encodeSeconds: .infinity)
        var verified = true
        for _ in 0..<(runs + 1) {                              // the first run is a warm-up and is not counted below
            counter.write([UInt32(0)])
            let timing = try execute { encoder in
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(counter, offset: 0, index: 0)
                for _ in 0..<dispatches { encoder.dispatchThreads(one, threadsPerThreadgroup: one) }
            }
            verified = verified && counter.read(UInt32.self, count: 1)[0] == UInt32(dispatches)
            best.gpuSeconds = min(best.gpuSeconds, timing.gpuSeconds)
            best.wallSeconds = min(best.wallSeconds, timing.wallSeconds)
            best.encodeSeconds = min(best.encodeSeconds, timing.encodeSeconds)
        }
        let each = 1e6 / Double(dispatches)
        return DispatchCostResult(dispatches: dispatches, runs: runs, gpuMicroseconds: best.gpuSeconds * each,
                                  wallMicroseconds: best.wallSeconds * each, encodeMicroseconds: best.encodeSeconds * each,
                                  verified: verified)
    }
}
