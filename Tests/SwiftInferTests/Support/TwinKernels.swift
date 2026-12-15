// Test support for verification layer 4b: deliberate out-of-bounds twins of the library kernels (plan 7.8, "Validation gate").
//
// Metal's shader validation reports an out-of-bounds access through its output only: the command buffer still completes without
// an error (plan 4.1a). So a gate that scans the output for `[GPUDebug]` is worth something only if it is shown to fire. A twin is
// a copy of a real kernel, taken from the bundled shader text, under the name `twin_<kernel>`, with its bounds guard cut out (a
// kernel that has no guard is launched with a forged size instead). It is launched once in bounds, where it must give the real
// kernel's result bit for bit, and once past its bounds, where validation must report it by name.
//
// Every buffer that a twin touches past its end is larger than 16 KiB. Metal packs smaller buffers together (a probe on this
// machine put 64-byte buffers 256 bytes apart), so an overshoot from a small buffer would land in a neighbor that belongs to a test
// running in parallel; a larger buffer has its own pages, and the overshoot stays in the slack of the last one. `TwinLaunch` checks
// that slack before it lets a launch go ahead.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

enum TwinError: Error, CustomStringConvertible {
    case kernelNotFound(String)
    case unbalancedBraces(String)
    case guardNotUnique(kernel: String, text: String, occurrences: Int)
    case noSlack(buffer: String, needed: Int, available: Int)

    var description: String {
        switch self {
        case .kernelNotFound(let name): return "the shader source has no kernel named '\(name)'"
        case .unbalancedBraces(let name): return "the braces of kernel '\(name)' do not balance"
        case .guardNotUnique(let kernel, let text, let occurrences):
            return "kernel '\(kernel)': the guard '\(text)' occurs \(occurrences) times, and exactly one is expected"
        case .noSlack(let buffer, let needed, let available):
            return "the \(buffer) buffer has \(available) bytes of slack after its end and the launch needs \(needed): "
                + "Metal's allocator no longer behaves as the twin tests assume, and an overshoot could damage another buffer"
        }
    }
}

/// Text surgery on the bundled shader source.
enum Twin {
    static let prefix = "twin_"

    /// The kernels that only measure the machine (`metal-info`); they are not part of the decoder.
    static let probes: Set<String> = ["add_one", "read_xor", "bump"]

    /// Every kernel declared in `source`, in order.
    static func kernelNames(in source: String) -> [String] {
        guard let expression = try? NSRegularExpression(pattern: #"kernel\s+void\s+(\w+)\s*\("#) else { return [] }
        let range = NSRange(source.startIndex..., in: source)
        return expression.matches(in: source, range: range).compactMap { match in
            Range(match.range(at: 1), in: source).map { String(source[$0]) }
        }
    }

    /// The text of kernel `name`, from `kernel void name(` to the brace that closes its body.
    static func text(of name: String, in source: String) throws -> String {
        guard let start = source.range(of: "kernel void \(name)(") else { throw TwinError.kernelNotFound(name) }
        var depth = 0
        var seenBody = false
        var index = start.upperBound
        while index < source.endIndex {
            switch source[index] {
            case "{":
                depth += 1
                seenBody = true
            case "}":
                depth -= 1
                if seenBody && depth == 0 { return String(source[start.lowerBound...index]) }
            default:
                break
            }
            index = source.index(after: index)
        }
        throw TwinError.unbalancedBraces(name)
    }

    /// The first statement of the kernel's body when it is an early return (`if (row >= rows) return;`), the bounds guard of a
    /// one-thread-per-element kernel. nil for a kernel that has none.
    static func guardStatement(in kernelText: String) -> String? {
        guard let body = kernelText.firstIndex(of: "{") else { return nil }
        guard let expression = try? NSRegularExpression(pattern: #"^\s*(if \([^\n]*\) return;)\s*$"#, options: [.anchorsMatchLines]) else { return nil }
        let rest = String(kernelText[kernelText.index(after: body)...])
        guard let match = expression.firstMatch(in: rest, range: NSRange(rest.startIndex..., in: rest)),
              let range = Range(match.range(at: 1), in: rest) else { return nil }
        return String(rest[range])
    }

    /// The kernel's guard, from the source.
    static func guardStatement(of kernel: String, in source: String) throws -> String? {
        guardStatement(in: try text(of: kernel, in: source))
    }

    /// `twin_<kernel>`: the kernel's text under a new name and, if `removingGuard`, without its bounds guard.
    static func make(_ kernel: String, removingGuard: Bool, in source: String) throws -> String {
        var text = try Self.text(of: kernel, in: source)
        text = text.replacingOccurrences(of: "kernel void \(kernel)(", with: "kernel void \(prefix)\(kernel)(")
        if removingGuard, let statement = guardStatement(in: text) {
            let occurrences = text.components(separatedBy: statement).count - 1
            guard occurrences == 1 else { throw TwinError.guardNotUnique(kernel: kernel, text: statement, occurrences: occurrences) }
            text = text.replacingOccurrences(of: statement, with: "/* the bounds guard is deliberately missing from this twin */")
        }
        return text
    }
}

// MARK: Launching

enum LaunchArgument {
    case buffer(MTLBuffer)
    case count(UInt32)
    case scalar(Float)
    /// A 64-bit constant, for the expert kernels' slab byte offset.
    case long(UInt64)
}

enum LaunchGrid {
    /// `dispatchThreads`: exactly this many threads, whatever the threadgroup size.
    case threads(width: Int, height: Int = 1, group: MTLSize)
    /// `dispatchThreadgroups`: this many threadgroups of this many threads, with `threadgroupMemory` bytes of memory at index 0 if non-zero.
    case groups(Int, threadsPerGroup: Int, threadgroupMemory: Int = 0)
    /// `dispatchThreadgroups` with a two-dimensional grid of threadgroups (the batch kernels: x is the row or head, y the batch tile or
    /// item), each of `threadsPerGroup` threads in x.
    case groups2D(width: Int, height: Int, threadsPerGroup: Int, threadgroupMemory: Int = 0)
}

/// One launch of a kernel or its twin. A launch is told whether to stay in bounds or to go past them, and keeps the buffers whose
/// slack the test inspects afterwards.
final class TwinLaunch {
    let context: MetalContext
    let pipeline: MTLComputePipelineState
    /// false: the sizes the real kernel is meant to run with. true: past them.
    let outOfBounds: Bool
    private(set) var watched: [(name: String, buffer: MTLBuffer, bytes: Int)] = []
    /// What the slack of a watched buffer holds before the launch (as a float, a tiny negative number), and what that of a buffer that is only read holds.
    static let sentinel: UInt8 = 0xA5
    static let readSentinel: UInt8 = 0x3C

    init(context: MetalContext, pipeline: MTLComputePipelineState, outOfBounds: Bool) {
        self.context = context
        self.pipeline = pipeline
        self.outOfBounds = outOfBounds
    }

    /// A buffer of exactly `values.count` floats. `overshoot`: how many bytes past its end a launch of this kind may read or write;
    /// the slack after the end is checked, and filled with a sentinel. With `watch`, the buffer is also kept so that a store into
    /// its slack can be seen afterwards.
    func floats(_ values: [Float], name: String, overshoot: Int = 0, watch: Bool = false) throws -> MTLBuffer {
        let buffer = try context.makeBuffer(length: values.count * MemoryLayout<Float>.stride)
        buffer.write(values)
        try prepare(buffer, name: name, overshoot: overshoot, watch: watch)
        return buffer
    }

    func bytes(_ values: [UInt8], name: String, overshoot: Int = 0, watch: Bool = false) throws -> MTLBuffer {
        let buffer = try context.makeBuffer(length: values.count)
        buffer.write(values)
        try prepare(buffer, name: name, overshoot: overshoot, watch: watch)
        return buffer
    }

    private func prepare(_ buffer: MTLBuffer, name: String, overshoot: Int, watch: Bool) throws {
        guard overshoot > 0, outOfBounds else { return }
        let slack = buffer.allocatedSize - buffer.length
        guard slack >= overshoot else { throw TwinError.noSlack(buffer: name, needed: overshoot, available: slack) }
        // Every slack that a launch may touch is filled, not only the watched ones, and with a different byte: a kernel that reads
        // one buffer's slack and stores into another's writes back what it read, and the store does not show if the two slacks
        // hold the same bytes, or if the one it read holds zero (`x[i] += y[i]`). The first runs of the add_residual and kv_append
        // twins did exactly that, and looked as if they had not gone out of bounds.
        memset(buffer.contents() + buffer.length, Int32(watch ? Self.sentinel : Self.readSentinel), slack)
        if watch { watched.append((name, buffer, overshoot)) }
    }

    /// Whether anything was stored into the first `bytes` bytes after the end of `buffer`.
    static func slackChanged(_ buffer: MTLBuffer, bytes: Int) -> Bool {
        UnsafeRawBufferPointer(start: buffer.contents() + buffer.length, count: bytes).contains { $0 != sentinel }
    }

    func run(_ arguments: [LaunchArgument], _ grid: LaunchGrid) throws {
        try context.execute { encoder in
            encoder.setComputePipelineState(pipeline)
            for (index, argument) in arguments.enumerated() {
                switch argument {
                case .buffer(let buffer):
                    encoder.setBuffer(buffer, offset: 0, index: index)
                case .count(var value):
                    encoder.setBytes(&value, length: MemoryLayout<UInt32>.size, index: index)
                case .scalar(var value):
                    encoder.setBytes(&value, length: MemoryLayout<Float>.size, index: index)
                case .long(var value):
                    encoder.setBytes(&value, length: MemoryLayout<UInt64>.size, index: index)
                }
            }
            switch grid {
            case .threads(let width, let height, let group):
                encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: group)
            case .groups(let count, let threads, let memory):
                if memory > 0 { encoder.setThreadgroupMemoryLength(memory, index: 0) }
                encoder.dispatchThreadgroups(
                    MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            case .groups2D(let width, let height, let threads, let memory):
                if memory > 0 { encoder.setThreadgroupMemoryLength(memory, index: 0) }
                encoder.dispatchThreadgroups(
                    MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
        }
    }
}

// MARK: The twins

/// One kernel family's twin: what to launch, in bounds and past them.
struct TwinCase: Sendable, CustomTestStringConvertible {
    let kernel: String
    /// The out-of-bounds launch stores past a buffer. (Otherwise it only loads past one, which leaves nothing to look at.)
    let stores: Bool
    /// The guard is cut out of the twin. false: the kernel has none, and the twin is the same text under another name.
    let removesGuard: Bool
    /// Runs one launch and returns what the kernel wrote, as floats.
    let run: @Sendable (TwinLaunch) throws -> [Float]
    /// What the in-bounds launch must produce, worked out on the CPU, or nil where the twin is compared with the real kernel only.
    let expected: (@Sendable () -> [Float])?

    var testDescription: String { kernel }
}

enum TwinCases {
    /// Elements of the vectors below: 4,608 floats are 18,432 bytes, which is over the 16 KiB under which Metal packs buffers.
    static let size = 4608
    /// How far past its end a launch goes, in elements.
    static let extra = 64
    static let overshootBytes = extra * MemoryLayout<Float>.stride

    static func gaussian(_ count: Int, seed: UInt64) -> [Float] {
        var random = SplitMix64(seed: seed)
        return random.gaussianVector(count: count, scale: 1).map { Float($0) }
    }

    static let threads256 = MTLSize(width: 256, height: 1, depth: 1)

    /// The twins, one per kernel family. `embed_row_f16`, `embed_row_bf16`, `gemv_f16` and `gemv_bf16` are the f32 kernel with another
    /// element type and the same guard; `siblings` says which twin stands for them, and a test checks their guards are equal.
    private static let denseCases: [TwinCase] = [
        TwinCase(kernel: "embed_row_f32", stores: true, removesGuard: true, run: { launch in
            let n = size
            let table = try launch.floats(gaussian(2 * n, seed: 1), name: "table")
            let out = try launch.floats([Float](repeating: 0, count: n), name: "out", overshoot: overshootBytes, watch: true)
            let width = n + (launch.outOfBounds ? extra : 0)
            try launch.run([.buffer(table), .buffer(out), .count(0), .count(UInt32(n))], .threads(width: width, group: threads256))
            return out.read(Float.self, count: n)
        }, expected: { Array(gaussian(2 * size, seed: 1).prefix(size)) }),

        TwinCase(kernel: "embed_row_q8_0", stores: true, removesGuard: true, run: { launch in
            let n = size
            let table = try launch.bytes(QuantReference.encodeQ8_0(gaussian(2 * n, seed: 2)).bytes, name: "table")
            let out = try launch.floats([Float](repeating: 0, count: n), name: "out", overshoot: overshootBytes, watch: true)
            let width = n + (launch.outOfBounds ? extra : 0)
            try launch.run([.buffer(table), .buffer(out), .count(0), .count(UInt32(n))], .threads(width: width, group: threads256))
            return out.read(Float.self, count: n)
        }, expected: { Array(QuantReference.decodeQ8_0(QuantReference.encodeQ8_0(gaussian(2 * size, seed: 2)).bytes).prefix(size).map { Float($0) }) }),

        TwinCase(kernel: "rmsnorm", stores: true, removesGuard: false, run: { launch in
            let n = size
            let x = try launch.floats(gaussian(n, seed: 3), name: "x", overshoot: overshootBytes)
            let weight = try launch.floats(gaussian(n, seed: 4).map { 1 + 0.1 * $0 }, name: "weight", overshoot: overshootBytes)
            let out = try launch.floats([Float](repeating: 0, count: n), name: "out", overshoot: overshootBytes, watch: true)
            // No guard to cut: the kernel trusts `count`, so the out-of-bounds launch tells it the vectors are longer than they are.
            let count = UInt32(n + (launch.outOfBounds ? extra : 0))
            try launch.run([.buffer(x), .buffer(weight), .buffer(out), .count(count), .scalar(1e-5)], .groups(1, threadsPerGroup: 256))
            return out.read(Float.self, count: n)
        }, expected: {
            let x = gaussian(size, seed: 3).map(Double.init), weight = gaussian(size, seed: 4).map { 1 + 0.1 * Double($0) }
            let scale = 1 / (x.reduce(0) { $0 + $1 * $1 } / Double(size) + 1e-5).squareRoot()
            return (0..<size).map { Float(x[$0] * scale * weight[$0]) }
        }),

        TwinCase(kernel: "gemv_f32", stores: true, removesGuard: true, run: { launch in
            // 4,098 rows is not a multiple of the 4 rows of a threadgroup, so the last threadgroup has two rows that do not exist.
            let rows = 4098, columns = 32
            let weights = try launch.floats(gaussian(rows * columns, seed: 5), name: "weights", overshoot: 2 * columns * 4)
            let x = try launch.floats(gaussian(columns, seed: 6), name: "x")
            let y = try launch.floats([Float](repeating: 0, count: rows), name: "y", overshoot: 8, watch: true)
            try launch.run([.buffer(weights), .buffer(x), .buffer(y), .count(UInt32(rows)), .count(UInt32(columns))],
                           .groups((rows + 3) / 4, threadsPerGroup: 128))
            return y.read(Float.self, count: rows)
        }, expected: {
            let rows = 4098, columns = 32
            let w = gaussian(rows * columns, seed: 5), x = gaussian(columns, seed: 6)
            return (0..<rows).map { r in Float((0..<columns).reduce(0.0) { $0 + Double(w[r * columns + $1]) * Double(x[$1]) }) }
        }),

        TwinCase(kernel: "gemv_q8_0", stores: true, removesGuard: true, run: { launch in
            let rows = 4098, columns = 64
            let weights = try launch.bytes(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 7)).bytes, name: "weights", overshoot: 2 * 2 * 34)
            let x = try launch.floats(gaussian(columns, seed: 8), name: "x")
            let y = try launch.floats([Float](repeating: 0, count: rows), name: "y", overshoot: 8, watch: true)
            try launch.run([.buffer(weights), .buffer(x), .buffer(y), .count(UInt32(rows)), .count(UInt32(columns))],
                           .groups((rows + 3) / 4, threadsPerGroup: 128))
            return y.read(Float.self, count: rows)
        }, expected: {
            let rows = 4098, columns = 64
            let w = QuantReference.decodeQ8_0(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 7)).bytes), x = gaussian(columns, seed: 8)
            return (0..<rows).map { r in Float((0..<columns).reduce(0.0) { $0 + w[r * columns + $1] * Double(x[$1]) }) }
        }),

        // One head of 8,320 features (4,160 pairs): the cosine and sine tables are 16,640 bytes, over the packing limit.
        TwinCase(kernel: "rope_norm", stores: true, removesGuard: true, run: { launch in
            try ropeLaunch(launch)
        }, expected: { ropeExpected(neox: false) }),
        TwinCase(kernel: "rope_neox", stores: true, removesGuard: true, run: { launch in
            try ropeLaunch(launch)
        }, expected: { ropeExpected(neox: true) }),

        // Two KV heads of 2,112 features, a cache of 3 positions: the key and value vectors are 4,224 floats, the stores 12,672.
        TwinCase(kernel: "kv_append", stores: true, removesGuard: true, run: { launch in
            let heads = 2, dimension = 2112, capacity = 3
            let width = heads * dimension, elements = heads * capacity * dimension
            let key = try launch.floats(gaussian(width, seed: 11), name: "key", overshoot: overshootBytes)
            let value = try launch.floats(gaussian(width, seed: 12), name: "value", overshoot: overshootBytes)
            let keys = try launch.floats([Float](repeating: 0, count: elements), name: "keys", overshoot: overshootBytes, watch: true)
            let values = try launch.floats([Float](repeating: 0, count: elements), name: "values", overshoot: overshootBytes, watch: true)
            let threads = width + (launch.outOfBounds ? extra : 0)
            // The last two counts are the head-major strides: capacity * dimension from one head to the next, dimension from one
            // position to the next (M6 gave the kernel the layout's strides instead of a fixed formula).
            try launch.run([.buffer(key), .buffer(value), .buffer(keys), .buffer(values), .count(UInt32(heads)), .count(UInt32(dimension)),
                            .count(UInt32(capacity)), .count(0), .count(0),
                            .count(UInt32(capacity * dimension)), .count(UInt32(dimension))],
                           .threads(width: threads, group: threads256))
            return keys.read(Float.self, count: elements) + values.read(Float.self, count: elements)
        }, expected: {
            // Position 0 of each head: head h's vector goes to the start of that head's `capacity` slots.
            let heads = 2, dimension = 2112, capacity = 3
            let key = gaussian(heads * dimension, seed: 11), value = gaussian(heads * dimension, seed: 12)
            var keys = [Float](repeating: 0, count: heads * capacity * dimension), values = keys
            for head in 0..<heads {
                for feature in 0..<dimension {
                    keys[head * capacity * dimension + feature] = key[head * dimension + feature]
                    values[head * capacity * dimension + feature] = value[head * dimension + feature]
                }
            }
            return keys + values
        }),

        // Two KV heads of 64 features and 40 cached positions: 20,480 bytes per store. The out-of-bounds launch says 60 positions are
        // visible, so the second head reads 20 positions past the end of the keys and of the values.
        TwinCase(kernel: "attention_decode", stores: false, removesGuard: false, run: { launch in
            let heads = 2, dimension = 64, capacity = 40
            let elements = heads * capacity * dimension
            let query = try launch.floats(gaussian(heads * dimension, seed: 13), name: "query")
            let keys = try launch.floats(gaussian(elements, seed: 14), name: "keys", overshoot: 20 * dimension * 4)
            let values = try launch.floats(gaussian(elements, seed: 15), name: "values", overshoot: 20 * dimension * 4)
            let out = try launch.floats([Float](repeating: 0, count: heads * dimension), name: "out")
            let visible = UInt32(capacity + (launch.outOfBounds ? 20 : 0))
            try launch.run([.buffer(query), .buffer(keys), .buffer(values), .buffer(out), .count(UInt32(dimension)), .count(UInt32(heads)),
                            .count(1), .count(UInt32(capacity)), .count(0), .count(visible), .scalar(0.125),
                            .count(UInt32(capacity * dimension)), .count(UInt32(dimension))],
                           .groups(heads, threadsPerGroup: 128, threadgroupMemory: StepEncoder.attentionScoreBytes(visible: Int(visible))))
            return out.read(Float.self, count: heads * dimension)
        }, expected: {
            let heads = 2, dimension = 64, capacity = 40
            let elements = heads * capacity * dimension
            let query = gaussian(heads * dimension, seed: 13).map(Double.init)
            let keys = gaussian(elements, seed: 14).map(Double.init), values = gaussian(elements, seed: 15).map(Double.init)
            var out = [Float](repeating: 0, count: heads * dimension)
            for head in 0..<heads {
                let base = head * capacity * dimension
                var scores = (0..<capacity).map { p in
                    0.125 * (0..<dimension).reduce(0.0) { $0 + query[head * dimension + $1] * keys[base + p * dimension + $1] }
                }
                let largest = scores.max() ?? 0
                scores = scores.map { Foundation.exp($0 - largest) }
                let total = scores.reduce(0, +)
                for feature in 0..<dimension {
                    let weighted = (0..<capacity).reduce(0.0) { $0 + scores[$1] * values[base + $1 * dimension + feature] }
                    out[head * dimension + feature] = Float(weighted / total)
                }
            }
            return out
        }),

        TwinCase(kernel: "swiglu", stores: true, removesGuard: true, run: { launch in
            let n = size
            let gate = try launch.floats(gaussian(n, seed: 16), name: "gate", overshoot: overshootBytes)
            let up = try launch.floats(gaussian(n, seed: 17), name: "up", overshoot: overshootBytes)
            let out = try launch.floats([Float](repeating: 0, count: n), name: "out", overshoot: overshootBytes, watch: true)
            let width = n + (launch.outOfBounds ? extra : 0)
            try launch.run([.buffer(gate), .buffer(up), .buffer(out), .count(UInt32(n))], .threads(width: width, group: threads256))
            return out.read(Float.self, count: n)
        }, expected: {
            let gate = gaussian(size, seed: 16).map(Double.init), up = gaussian(size, seed: 17).map(Double.init)
            var result = [Float](repeating: 0, count: size)
            for i in 0..<size {
                let value: Double = gate[i] / (1 + Foundation.exp(-gate[i])) * up[i]
                result[i] = Float(value)
            }
            return result
        }),

        TwinCase(kernel: "add_residual", stores: true, removesGuard: true, run: { launch in
            let n = size
            let x = try launch.floats(gaussian(n, seed: 18), name: "x", overshoot: overshootBytes, watch: true)
            let y = try launch.floats(gaussian(n, seed: 19), name: "y", overshoot: overshootBytes)
            let width = n + (launch.outOfBounds ? extra : 0)
            try launch.run([.buffer(x), .buffer(y), .count(UInt32(n))], .threads(width: width, group: threads256))
            return x.read(Float.self, count: n)
        }, expected: { zip(gaussian(size, seed: 18), gaussian(size, seed: 19)).map { $0 + $1 } }),
    ]

    /// The MoE kernels. Kept apart from the dense cases so that the Swift type checker is not asked to solve one huge
    /// array literal; each piece is checked on its own.
    private static let moeCases: [TwinCase] = [
        // One expert of a 4,098-row Q8_0 tensor: the same guard and the same overshoot as gemv_q8_0, with the id read on the GPU.
        TwinCase(kernel: "gemv_q8_0_experts", stores: true, removesGuard: true, run: { launch in
            let rows = 4098, columns = 32, slot = 1
            let weights = try launch.bytes(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 31)).bytes,
                                           name: "weights", overshoot: 2 * 34)
            let ids = try launch.bytes([UInt8](repeating: 0, count: 64), name: "ids")
            let x = try launch.floats(gaussian(columns, seed: 32), name: "x")
            let y = try launch.floats([Float](repeating: 0, count: rows), name: "y", overshoot: 8, watch: true)
            try launch.run([.buffer(weights), .buffer(x), .buffer(y), .count(UInt32(rows)), .count(UInt32(columns)),
                            .buffer(ids), .count(UInt32(slot)), .long(UInt64(34 * rows))],
                           .groups((rows + 3) / 4, threadsPerGroup: 128))
            return y.read(Float.self, count: rows)
        }, expected: {
            let rows = 4098, columns = 32
            let w = QuantReference.decodeQ8_0(QuantReference.encodeQ8_0(gaussian(rows * columns, seed: 31)).bytes)
            let x = gaussian(columns, seed: 32)
            var result = [Float](repeating: 0, count: rows)
            for r in 0..<rows {
                var total = 0.0
                for c in 0..<columns { total += w[r * columns + c] * Double(x[c]) }
                result[r] = Float(total)
            }
            return result
        }),

        // The router with a forged `usedCount`: every id and weight it writes after the eighth is past its buffers.
        TwinCase(kernel: "moe_router_topk", stores: true, removesGuard: false, run: { launch in
            let experts = 8
            let stored = 4800
            let logits = try launch.floats(gaussian(experts, seed: 41), name: "logits")
            let ids = try launch.floats([Float](repeating: 0, count: stored), name: "ids", overshoot: 4, watch: true)
            let weights = try launch.floats([Float](repeating: 0, count: stored), name: "weights", overshoot: 4, watch: true)
            let used = UInt32(launch.outOfBounds ? stored + 1 : 8)
            try launch.run([.buffer(logits), .buffer(ids), .buffer(weights), .count(UInt32(experts)), .count(used),
                            .count(0), .scalar(1)], .groups(1, threadsPerGroup: 1, threadgroupMemory: 32))
            // The ids are UInt32 in the buffer; reading them as Float would compare bit patterns.
            return ids.read(UInt32.self, count: 8).map { Float($0) } + weights.read(Float.self, count: 8)
        }, expected: {
            let logits: [Float] = gaussian(8, seed: 41).map { Float($0) }
            let route: MoERoute = try! cpuRoute(layer: 0, logits: logits, usedCount: 8, renormalize: false, scale: 1)
            var result: [Float] = []
            for id in route.expertIDs { result.append(Float(id)) }
            result.append(contentsOf: route.weights)
            return result
        }),

        // The combine kernel with a forged `count`: its stores go past `out`, and its reads stay inside a wider output buffer.
        TwinCase(kernel: "moe_combine", stores: true, removesGuard: true, run: { launch in
            let count = 4608, used = 2
            let outputs = try launch.floats(gaussian(used * (count + extra), seed: 42), name: "outputs")
            let weights = try launch.floats([0.25, 0.75], name: "weights")
            let out = try launch.floats([Float](repeating: 0, count: count), name: "out", overshoot: overshootBytes, watch: true)
            // The out-of-bounds launch asks for more threads, not for a bigger `count`: the kernel's guard must be the thing
            // that stops it, as for every other thread-per-element kernel.
            let width = count + (launch.outOfBounds ? extra : 0)
            try launch.run([.buffer(outputs), .buffer(weights), .buffer(out), .count(UInt32(count)), .count(UInt32(used))],
                           .threads(width: width, group: threads256))
            return out.read(Float.self, count: count)
        }, expected: {
            let count = 4608, used = 2
            let outputs = gaussian(used * count, seed: 42)
            let weights: [Float] = [0.25, 0.75]
            var result = [Float](repeating: 0, count: count)
            for i in 0..<count {
                var total = 0.0
                for k in 0..<used { total += Double(weights[k]) * Double(outputs[k * count + i]) }
                result[i] = Float(total)
            }
            return result
        }),

    ]

    static let all: [TwinCase] = denseCases + moeCases + batchCases

    /// The kernels of the library that a twin stands for without being a twin itself: the same guard, another element type.
    static let siblings: [String: String] = [
        "embed_row_f16": "embed_row_f32", "embed_row_bf16": "embed_row_f32",
        "gemv_f16": "gemv_f32", "gemv_bf16": "gemv_f32",
        "gemv_f32_experts": "gemv_q8_0_experts", "gemv_f16_experts": "gemv_q8_0_experts",
        "gemv_bf16_experts": "gemv_q8_0_experts", "gemv_q4_0_experts": "gemv_q8_0_experts",
        "gemv_q4_0": "gemv_q8_0", "gemv_q6_K": "gemv_q8_0", "embed_row_q4_0": "embed_row_q8_0",
        // M13: the batch kernels whose guard is the single-token kernel's text, and whose grid has the one new dimension (the batch),
        // which is exact (`dispatchThreads` with the batch as the height) or covered by the twin of a sibling that has it.
        "embed_row_f32_batch": "embed_row_f32", "embed_row_f16_batch": "embed_row_f32", "embed_row_bf16_batch": "embed_row_f32",
        "embed_row_q8_0_batch": "embed_row_q8_0", "embed_row_q4_0_batch": "embed_row_q8_0",
        "rope_norm_batch": "rope_norm", "rope_neox_batch": "rope_neox", "kv_append_batch": "kv_append",
        "moe_combine_batch": "moe_combine", "moe_router_topk_batch": "moe_router_topk",
        "gemv_f32_batch": "gemv_q8_0_batch", "gemv_f16_batch": "gemv_q8_0_batch", "gemv_bf16_batch": "gemv_q8_0_batch",
        "gemv_q4_0_batch": "gemv_q8_0_batch", "gemv_q6_K_batch": "gemv_q8_0_batch",
        "gemv_f32_experts_batch": "gemv_q8_0_experts_batch", "gemv_f16_experts_batch": "gemv_q8_0_experts_batch",
        "gemv_bf16_experts_batch": "gemv_q8_0_experts_batch", "gemv_q4_0_experts_batch": "gemv_q8_0_experts_batch",
    ]

    /// What rope_norm (adjacent features) or rope_neox (features half a head apart) must give on the shape of `ropeLaunch`.
    private static func ropeExpected(neox: Bool) -> [Float] {
        let pairs = 4160
        let x = gaussian(2 * pairs, seed: 9), angle = gaussian(pairs, seed: 10)
        var out = x
        for pair in 0..<pairs {
            let (first, second) = neox ? (pair, pair + pairs) : (2 * pair, 2 * pair + 1)
            let cosine = Float(Foundation.cos(Double(angle[pair]))), sine = Float(Foundation.sin(Double(angle[pair])))
            out[first] = x[first] * cosine - x[second] * sine
            out[second] = x[first] * sine + x[second] * cosine
        }
        return out
    }

    /// Both RoPE kernels run on the same shape: one head, `pairs` pairs, an angle table of `pairs` entries.
    private static func ropeLaunch(_ launch: TwinLaunch) throws -> [Float] {
        let pairs = 4160, dimension = 2 * pairs
        let extraPairs = 16
        let x = try launch.floats(gaussian(dimension, seed: 9), name: "x", overshoot: 2 * extraPairs * 4 + 4, watch: true)
        let cosines = try launch.floats(gaussian(pairs, seed: 10).map { Float(Foundation.cos(Double($0))) }, name: "cosines", overshoot: extraPairs * 4)
        let sines = try launch.floats(gaussian(pairs, seed: 10).map { Float(Foundation.sin(Double($0))) }, name: "sines", overshoot: extraPairs * 4)
        let width = pairs + (launch.outOfBounds ? extraPairs : 0)
        try launch.run([.buffer(x), .buffer(cosines), .buffer(sines), .count(UInt32(dimension)), .count(UInt32(pairs))],
                       .threads(width: width, height: 1, group: MTLSize(width: 32, height: 1, depth: 1)))
        return x.read(Float.self, count: dimension)
    }
}
