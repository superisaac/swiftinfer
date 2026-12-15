// M13 tests, part 3: every batch kernel is the single-token kernel it extends, row by row, bit for bit (plan 7.12, decision D18).
//
// `KernelParity` checks the batch kernels against the CPU functions, within the tolerance of Float32 against Double. That says they
// are right, and not that they are the *same arithmetic* as the single-token kernels, which is what the model-level guarantee needs
// ("a sequence's logits do not depend on what else is in the batch", checked with `==` in MetalBatchTests). The difference is easy
// to introduce: a fused multiply-add where the other kernel has a multiply and an add, a reduction in another order, another number
// of threads. Each test here runs the batch kernel on a batch and the single-token kernel on each row, and compares with `==`.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M13 · The batch kernels equal the single-token kernels, row by row")
struct MetalBatchKernelTests {
    /// Batch sizes that straddle the tiles of `gemv_*_batch` (1, 2, 4 and 8 vectors): each tile exactly full (1, 2, 4, 8) and ragged
    /// (3 in a tile of 4; 5, 6 and 7 in a tile of 8), and past eight, one full tile and a ragged one (9), then whole tiles (24) and
    /// three tiles with a ragged last one (17).
    static let batchSizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 24]

    private static func rows(_ values: [Float], width: Int, count: Int) -> [[Float]] {
        (0..<count).map { Array(values[$0 * width ..< ($0 + 1) * width]) }
    }

    private func items(_ records: [BatchItemRecord], on gpu: GPU) throws -> MTLBuffer {
        let buffer = try gpu.context.makeBuffer(length: max(records.count, 1) * MemoryLayout<BatchItemRecord>.stride)
        buffer.write(records)
        return buffer
    }

    // MARK: Constants shared with the shader

    @Test("the host's tile size is the shader's GEMV_BATCH_MAX, and the rows per threadgroup are the shader's")
    func constantsAgree() throws {
        let source = try MetalContext.bundledShaderSource()
        func constant(_ name: String) -> Int? {
            guard let expression = try? NSRegularExpression(pattern: "constant uint \(name) = (\\d+);"),
                  let match = expression.firstMatch(in: source, range: NSRange(source.startIndex..., in: source)),
                  let range = Range(match.range(at: 1), in: source) else { return nil }
            return Int(source[range])
        }
        #expect(constant("GEMV_BATCH_MAX") == StepEncoder.gemvBatchMax)
        #expect(constant("GEMV_ROWS_PER_GROUP") == StepEncoder.gemvRowsPerGroup)
        // The tiles the host builds are the powers of two up to the largest, and the shader reads them as function constant 0.
        #expect(StepEncoder.gemvTiles == Array(sequence(first: 1, next: { $0 < StepEncoder.gemvBatchMax ? $0 * 2 : nil })))
        let tileConstant = try NSRegularExpression(pattern: #"constant uint GEMV_TILE_VALUE \[\[function_constant\(0\)\]\];"#)
        #expect(tileConstant.firstMatch(in: source, range: NSRange(source.startIndex..., in: source)) != nil,
                "GEMV_TILE must be function constant 0: it is the index MetalContext.pipeline(_:constant:) sets")
        // The batch item the kernels read is four words, and the Swift record is the same four.
        #expect(MemoryLayout<BatchItemRecord>.stride == 16 && MemoryLayout<BatchItemRecord>.size == 16)
        let layout = try NSRegularExpression(pattern: #"struct BatchItem \{\s*uint token;\s*uint slot;\s*uint position;\s*uint reserved;\s*\};"#)
        #expect(layout.firstMatch(in: source, range: NSRange(source.startIndex..., in: source)) != nil,
                "BatchItem must be token, slot, position, reserved: the order of BatchItemRecord")
    }

    @Test("rmsnorm_batch runs with the number of threads of rmsnorm: the grouping of the sum depends on it")
    func normThreadsAgree() throws {
        let kernels = try KernelSet(context: try MetalContext())
        #expect(StepEncoder.rmsNormBatchThreads(kernels) == min(256, kernels.rmsNorm.maxTotalThreadsPerThreadgroup) / 32 * 32)
    }

    // MARK: GEMV

    struct GemvCase: CustomTestStringConvertible, Sendable {
        let type: GGMLType
        let rows: Int
        let columns: Int
        var testDescription: String { "\(type.name) \(rows) x \(columns)" }
    }

    /// Every format with a kernel, on a shape that is a multiple of everything and on ragged ones (rows that are not a multiple of the
    /// four of a threadgroup, columns that are a handful of blocks).
    static let gemvCases: [GemvCase] = {
        var cases: [GemvCase] = []
        for type in [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0] {
            cases += [GemvCase(type: type, rows: 576, columns: 576), GemvCase(type: type, rows: 7, columns: 64),
                      GemvCase(type: type, rows: 41, columns: 96), GemvCase(type: type, rows: 1536, columns: 576)]
        }
        cases += [GemvCase(type: .q6_K, rows: 1536, columns: 512), GemvCase(type: .q6_K, rows: 5, columns: 256)]
        // OLMoE's shapes, whose columns are a whole number of 128-column steps (no scalar tail at all): the projections, the router
        // (F32) and the experts' matrices as dense ones.
        cases += [GemvCase(type: .q8_0, rows: 2048, columns: 2048), GemvCase(type: .q8_0, rows: 2048, columns: 1024),
                  GemvCase(type: .q4_0, rows: 1024, columns: 2048), GemvCase(type: .f32, rows: 64, columns: 2048)]
        return cases
    }()

    @Test("every row of a batched GEMV equals the single-vector GEMV of that vector bit for bit, at every batch size", arguments: MetalBatchKernelTests.gemvCases)
    func gemvRows(_ item: GemvCase) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 11)
        let bytes = random.matrixBytes(type: item.type, rows: item.rows, columns: item.columns, scale: 1 / Double(item.columns).squareRoot())
        let weight = try gpu.weight(bytes, type: item.type, rows: item.rows, columns: item.columns, offset: 96)
        let widest = Self.batchSizes.max() ?? 1
        let vectors = Self.rows(random.floats(widest * item.columns), width: item.columns, count: widest)

        let singles = try vectors.map { vector -> [Float] in
            let input = try gpu.buffer(vector)
            let out = try gpu.zeros(item.rows)
            try gpu.run { try $0.gemv(weight, x: input, into: out) }
            return out.read(Float.self, count: item.rows)
        }
        for size in Self.batchSizes {
            let input = try gpu.buffer(vectors.prefix(size).flatMap { $0 })
            let out = try gpu.zeros(size * item.rows)
            try gpu.run { try $0.gemvBatch(weight, x: input, into: out, batch: size) }
            let batched = Self.rows(out.read(Float.self, count: size * item.rows), width: item.rows, count: size)
            for row in 0..<size {
                #expect(batched[row] == singles[row], "\(item.testDescription), batch \(size), row \(row) differs from the single-vector kernel")
            }
        }
    }

    @Test("a batched GEMV writes nothing past its batch, at every batch size: the rows after the last one are untouched",
          arguments: [1, 2, 3, 4, 5, 7, 8, 9, 11, 16, 17])
    func gemvWritesOnlyItsRows(_ size: Int) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 12)
        let rows = 13, columns = 64
        let bytes = random.matrixBytes(type: .q8_0, rows: rows, columns: columns, scale: 0.1)
        let weight = try gpu.weight(bytes, type: .q8_0, rows: rows, columns: columns)
        let input = try gpu.buffer(random.floats(size * columns))
        let guardValue: Float = 12_345
        let spare = 9
        let out = try gpu.buffer([Float](repeating: guardValue, count: (size + spare) * rows))
        try gpu.run { try $0.gemvBatch(weight, x: input, into: out, batch: size) }
        let all = out.read(Float.self, count: (size + spare) * rows)
        #expect(all[(size * rows)...].allSatisfy { $0 == guardValue }, "batch \(size): rows past the batch must keep their value")
        #expect(all[..<(size * rows)].allSatisfy { $0 != guardValue }, "batch \(size): every row of the batch must be written")
    }

    @Test("a batch takes the smallest tile that holds it, at most eight: 1, 2, 4, 8, and whole tiles of 8 beyond",
          arguments: [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (7, 8), (8, 8), (9, 8), (16, 8), (17, 8), (1000, 8)])
    func tilePolicy(_ batch: Int, _ tile: Int) {
        #expect(StepEncoder.gemvTile(batch: batch) == tile)
    }

    /// The function constant must reach the compiler. A pipeline of tile T dispatched with the grid of ONE tile row computes the first
    /// T vectors of a batch of eight and leaves the rest alone; a pipeline that ignored its constant (and took the default eight)
    /// would write all of them. The other tests cannot tell the two apart: they dispatch the grid that matches the tile, so a kernel
    /// that took eight vectors where the host asked for two would still pass them.
    @Test("every tile's pipeline takes exactly its own number of vectors, and a kernel built without the constant takes eight",
          arguments: [1, 2, 4, 8, 0])
    func tilesAreSpecialized(_ tile: Int) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 15)
        let rows = 8, columns = 64, vectors = 8
        let bytes = random.matrixBytes(type: .q8_0, rows: rows, columns: columns, scale: 0.1)
        let weight = try gpu.weight(bytes, type: .q8_0, rows: rows, columns: columns)
        let input = try gpu.buffer(random.floats(vectors * columns))
        let guardValue: Float = 12_345
        let out = try gpu.buffer([Float](repeating: guardValue, count: vectors * rows))
        try gpu.run { encoder in
            // tile 0 stands for "no constant": the pipeline the twins and `pipeline(_:)` build.
            let pipeline = tile == 0 ? try gpu.context.pipeline("gemv_q8_0_batch") : try encoder.kernels.gemvBatch(for: .q8_0, tile: tile)
            encoder.encoder.setComputePipelineState(pipeline)
            encoder.bind(weight, 0)
            encoder.bind(input, 1)
            encoder.bind(out, 2)
            encoder.setCount(rows, 3)
            encoder.setCount(columns, 4)
            encoder.setCount(vectors, 5)
            encoder.encoder.dispatchThreadgroups(
                MTLSize(width: rows / StepEncoder.gemvRowsPerGroup, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * StepEncoder.gemvRowsPerGroup, height: 1, depth: 1))
        }
        let all = out.read(Float.self, count: vectors * rows)
        let expected = tile == 0 ? StepEncoder.gemvBatchMax : tile
        for vector in 0..<vectors {
            let written = all[vector * rows ..< (vector + 1) * rows].allSatisfy { $0 != guardValue }
            #expect(written == (vector < expected), "tile \(tile): vector \(vector) should \(vector < expected ? "" : "not ")have been computed")
        }
    }

    @Test("a tile that is not one of the built ones is refused, not rounded")
    func unknownTileIsRefused() throws {
        let kernels = try KernelSet(context: try MetalContext())
        for tile in [0, 3, 5, 16, -1] {
            #expect(throws: MetalError.self) { try kernels.gemvBatch(for: .q8_0, tile: tile) }
        }
    }

    // MARK: Embedding, norm, RoPE

    @Test("a batched embedding gives each row the single-token kernel's, for every format that has one",
          arguments: [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0])
    func embedRows(_ type: GGMLType) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 13)
        let rows = 50, columns = 96
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 0.5)
        let tokens = [7, 0, 49, 7, 23, 1, 49, 30, 2]
        let table = try gpu.weight(bytes, type: type, rows: rows, columns: columns, offset: 64)
        let out = try gpu.zeros(tokens.count * columns)
        let records = try items(tokens.map { BatchItemRecord(token: UInt32($0), slot: 0, position: 0) }, on: gpu)
        try gpu.run { try $0.embedRows(table, items: records, batch: tokens.count, into: out) }
        let batched = Self.rows(out.read(Float.self, count: tokens.count * columns), width: columns, count: tokens.count)
        for (row, token) in tokens.enumerated() {
            let single = try gpu.embedRow(type, rows: rows, columns: columns, bytes: bytes, token: token, offset: 64)
            #expect(batched[row] == single, "\(type.name) row \(row) (token \(token))")
        }
    }

    @Test("a batched RMSNorm normalizes each row exactly as the single-vector kernel does, at feature counts around the thread count",
          arguments: [1, 5, 32, 33, 64, 576, 1000, 2048, 4096])
    func rmsNormRows(_ count: Int) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 14)
        let size = 5
        let x = random.floats(size * count, scale: 2, offset: 0.3)
        let gamma = random.floats(count, scale: 0.2, offset: 1)
        let weight = try gpu.weight(QuantReference.f32Bytes(gamma), type: .f32, rows: 1, columns: count)
        let input = try gpu.buffer(x)
        let out = try gpu.zeros(size * count)
        try gpu.run { $0.rmsNormRows(input, weight: weight, into: out, rows: size, epsilon: 1e-5) }
        let batched = Self.rows(out.read(Float.self, count: size * count), width: count, count: size)
        for (row, vector) in Self.rows(x, width: count, count: size).enumerated() {
            #expect(batched[row] == (try gpu.rmsNorm(vector, gamma: gamma, epsilon: 1e-5)), "count \(count), row \(row)")
        }
    }

    @Test("a batched RoPE rotates each row exactly as the single-vector kernel does, with the row's own position",
          arguments: [RopeStyle.norm, .neox])
    func ropeRows(_ style: RopeStyle) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 15)
        let heads = 5, headDimension = 64, rotated = 32
        let positions = [0, 1, 1234, 7, 99, 4095, 3]
        let width = heads * headDimension
        let x = random.floats(positions.count * width)
        let angles = positions.map { RopeAngles(position: $0, rotatedFeatures: rotated, base: 100_000) }
        let vector = try gpu.buffer(x)
        let cosines = try gpu.buffer(angles.flatMap { $0.cosines.map(Float.init) })
        let sines = try gpu.buffer(angles.flatMap { $0.sines.map(Float.init) })
        try gpu.run {
            $0.ropeBatch(vector, cosines: cosines, sines: sines, headCount: heads, headDimension: headDimension, pairs: rotated / 2,
                         style: style, batch: positions.count)
        }
        let batched = Self.rows(vector.read(Float.self, count: x.count), width: width, count: positions.count)
        for (row, position) in positions.enumerated() {
            let single = try gpu.rope(Array(x[row * width ..< (row + 1) * width]), style: style, heads: heads, headDimension: headDimension,
                                      rotated: rotated, position: position, base: 100_000)
            #expect(batched[row] == single, "\(style.rawValue), row \(row), position \(position)")
        }
    }

    // MARK: Attention

    @Test("batched attention gives each item the single-token kernel's output over its own slot's first position + 1 positions, in both layouts",
          arguments: KVLayoutStyle.allCases)
    func attentionItems(_ style: KVLayoutStyle) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 16)
        let layers = 2, kvHeads = 3, queryHeads = 9, headDimension = 64, capacity = 300, slots = 3, layer = 1
        let layout = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: headDimension, capacity: capacity,
                                  slotCount: slots, style: style)
        let keys = random.floats(layout.elementCount)
        let values = random.floats(layout.elementCount)
        let cache = try MetalKVCache(layout: layout, context: gpu.context)
        cache.keys.write(keys)
        cache.values.write(values)

        // Items in several slots, one of them a run of consecutive positions (a prefill chunk), one at the first position and one at the last.
        let placements: [(slot: Int, position: Int)] = [(0, 39), (1, 299), (2, 0), (1, 5), (1, 6), (1, 7), (0, 3), (2, 150)]
        let width = queryHeads * headDimension
        let query = random.floats(placements.count * width)
        let records = try items(placements.map { BatchItemRecord(token: 0, slot: UInt32($0.slot), position: UInt32($0.position)) }, on: gpu)
        let out = try gpu.zeros(placements.count * width)
        let input = try gpu.buffer(query)
        try gpu.run {
            $0.attentionBatch(query: input, cache: cache, items: records, layer: layer, maxVisible: 300, queryHeadCount: queryHeads,
                              batch: placements.count, into: out)
        }
        let batched = Self.rows(out.read(Float.self, count: placements.count * width), width: width, count: placements.count)

        let single = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: headDimension, capacity: capacity, style: style)
        for (row, placement) in placements.enumerated() {
            // The one-slot cache that holds this item's slot, as the single-token kernel sees it.
            let own = try MetalKVCache(layout: single, context: gpu.context)
            let start = placement.slot * layout.slotStride
            own.keys.write(Array(keys[start ..< start + single.elementCount]))
            own.values.write(Array(values[start ..< start + single.elementCount]))
            let alone = try gpu.zeros(width)
            let vector = try gpu.buffer(Array(query[row * width ..< (row + 1) * width]))
            try gpu.run { $0.attention(query: vector, cache: own, layer: layer, visible: placement.position + 1, queryHeadCount: queryHeads, into: alone) }
            #expect(batched[row] == alone.read(Float.self, count: width), "\(style.rawValue): slot \(placement.slot), position \(placement.position)")
        }
    }

    // MARK: Mixture of experts

    @Test("the batched router picks the single-token router's experts with its weights, bit for bit, for every item",
          arguments: [(8, 2, false, Float(1)), (64, 8, false, Float(1)), (4, 2, true, Float(3)), (16, 16, true, Float(1))])
    func routerItems(_ experts: Int, _ used: Int, _ renormalize: Bool, _ scale: Float) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 17)
        let size = 9
        let logits = random.floats(size * experts, scale: 3)
        let idsBuffer = try gpu.context.makeBuffer(length: size * used * MemoryLayout<UInt32>.stride)
        let weightsBuffer = try gpu.zeros(size * used)
        let input = try gpu.buffer(logits)
        try gpu.run {
            $0.moeRouterTopKBatch(logits: input, ids: idsBuffer, idsOffset: 0, weights: weightsBuffer, weightsOffset: 0, expertCount: experts,
                                  usedCount: used, renormalize: renormalize, scale: scale, batch: size)
        }
        let ids = idsBuffer.read(UInt32.self, count: size * used)
        let weights = weightsBuffer.read(Float.self, count: size * used)
        for item in 0..<size {
            let one = try gpu.buffer(Array(logits[item * experts ..< (item + 1) * experts]))
            let singleIDs = try gpu.context.makeBuffer(length: used * MemoryLayout<UInt32>.stride)
            let singleWeights = try gpu.zeros(used)
            try gpu.run {
                $0.moeRouterTopK(logits: one, ids: singleIDs, idsOffset: 0, weights: singleWeights, weightsOffset: 0, expertCount: experts,
                                 usedCount: used, renormalize: renormalize, scale: scale)
            }
            #expect(Array(ids[item * used ..< (item + 1) * used]) == singleIDs.read(UInt32.self, count: used), "item \(item): the experts")
            #expect(Array(weights[item * used ..< (item + 1) * used]) == singleWeights.read(Float.self, count: used), "item \(item): the weights")
        }
    }

    struct ExpertShape: CustomTestStringConvertible, Sendable {
        let type: GGMLType
        let experts: Int
        let rowsPerExpert: Int
        let columns: Int
        let used: Int
        let size: Int
        var testDescription: String { "\(type.name), \(experts) experts of \(rowsPerExpert) x \(columns), \(used) used, a batch of \(size)" }
    }

    /// Every format on rows of 96 columns (the scalar tail alone: 96 is under one 128-column step) and on 160 (one step and a tail),
    /// then OLMoE's gate and up shape in the two formats of its files (sixteen steps and no tail), and its down shape.
    static let expertShapes: [ExpertShape] = {
        var shapes: [ExpertShape] = []
        for type in [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0] {
            shapes.append(ExpertShape(type: type, experts: 5, rowsPerExpert: 37, columns: 96, used: 3, size: 4))
            shapes.append(ExpertShape(type: type, experts: 4, rowsPerExpert: 13, columns: 160, used: 2, size: 3))
        }
        for type in [GGMLType.q8_0, .q4_0] {
            shapes.append(ExpertShape(type: type, experts: 8, rowsPerExpert: 1024, columns: 2048, used: 8, size: 3))
            shapes.append(ExpertShape(type: type, experts: 8, rowsPerExpert: 2048, columns: 1024, used: 8, size: 3))
        }
        return shapes
    }()

    @Test("a batched expert GEMV gives every (item, expert) pair the single-token kernel's result bit for bit, in both ways of addressing the input",
          arguments: MetalBatchKernelTests.expertShapes)
    func expertPairs(_ shape: ExpertShape) throws {
        let gpu = try GPU()
        let (type, experts, rowsPerExpert, columns, used, size) = (shape.type, shape.experts, shape.rowsPerExpert, shape.columns, shape.used, shape.size)
        var random = ParityRandom(seed: 18)
        let bytes = random.matrixBytes(type: type, rows: experts * rowsPerExpert, columns: columns, scale: 0.1)
        let weight = try gpu.weight(bytes, type: type, rows: experts * rowsPerExpert, columns: columns)
        let ids = (0..<size * used).map { _ in UInt32(Int(random.uniform() * Double(experts)) % experts) }
        let idBuffer = try gpu.context.makeBuffer(length: ids.count * MemoryLayout<UInt32>.stride)
        idBuffer.write(ids)
        let rowBytes = try #require(type.rowByteCount(columns: columns))

        for perPair in [false, true] {
            let vectors = random.floats((perPair ? size * used : size) * columns)
            let input = try gpu.buffer(vectors)
            let out = try gpu.zeros(size * used * rowsPerExpert)
            try gpu.run {
                try $0.gemvExpertsBatch(weight, x: input, into: out, ids: idBuffer, idsOffset: 0, used: used,
                                        itemStride: perPair ? used * columns : columns, slotStride: perPair ? columns : 0,
                                        slabBytes: rowBytes * rowsPerExpert, rowsPerExpert: rowsPerExpert, batch: size)
            }
            let batched = Self.rows(out.read(Float.self, count: size * used * rowsPerExpert), width: rowsPerExpert, count: size * used)
            for pair in 0..<size * used {
                let vector = perPair ? pair : pair / used
                let alone = try gpu.zeros(rowsPerExpert)
                let one = try gpu.buffer(Array(vectors[vector * columns ..< (vector + 1) * columns]))
                try gpu.run {
                    try $0.gemvExperts(weight, x: one, xOffset: 0, into: alone, yOffset: 0, ids: idBuffer, idsOffset: pair * 4, slot: 0,
                                       slabBytes: rowBytes * rowsPerExpert, rowsPerExpert: rowsPerExpert)
                }
                #expect(batched[pair] == alone.read(Float.self, count: rowsPerExpert),
                        "\(type.name), \(perPair ? "per pair" : "per item"), pair \(pair)")
            }
        }
    }

    @Test("the batched combine sums each item's experts exactly as the single-token kernel does")
    func combineItems() throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 19)
        let used = 4, count = 100, size = 6
        let outputs = random.floats(size * used * count)
        let weights = random.floats(size * used, scale: 0.3)
        let out = try gpu.zeros(size * count)
        let outputsBuffer = try gpu.buffer(outputs)
        let weightsBuffer = try gpu.buffer(weights)
        try gpu.run {
            $0.moeCombineBatch(expertOutputs: outputsBuffer, weights: weightsBuffer, weightsOffset: 0, usedCount: used, count: count,
                               batch: size, into: out)
        }
        let batched = Self.rows(out.read(Float.self, count: size * count), width: count, count: size)
        for item in 0..<size {
            let alone = try gpu.zeros(count)
            let one = try gpu.buffer(Array(outputs[item * used * count ..< (item + 1) * used * count]))
            let oneWeights = try gpu.buffer(Array(weights[item * used ..< (item + 1) * used]))
            try gpu.run { $0.moeCombine(expertOutputs: one, weights: oneWeights, weightsOffset: 0, usedCount: used, count: count, into: alone) }
            #expect(batched[item] == alone.read(Float.self, count: count), "item \(item)")
        }
    }

    // MARK: Cache and gather

    @Test("the batched append writes each item's key and value to its own slot, layer and position, and nowhere else, in both layouts",
          arguments: KVLayoutStyle.allCases)
    func appendItems(_ style: KVLayoutStyle) throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 20)
        let layout = try KVLayout(layerCount: 3, headCount: 2, headDimension: 8, capacity: 9, slotCount: 4, style: style)
        let cache = try MetalKVCache(layout: layout, context: gpu.context)
        let marker: Float = -7.5
        cache.keys.write([Float](repeating: marker, count: layout.elementCount))
        cache.values.write([Float](repeating: marker, count: layout.elementCount))
        let placements: [(slot: Int, position: Int)] = [(3, 8), (0, 0), (2, 4), (2, 5), (1, 0), (3, 0)]
        let width = layout.headCount * layout.headDimension
        let key = random.floats(placements.count * width)
        let value = random.floats(placements.count * width)
        let records = try items(placements.map { BatchItemRecord(token: 0, slot: UInt32($0.slot), position: UInt32($0.position)) }, on: gpu)
        let keyBuffer = try gpu.buffer(key)
        let valueBuffer = try gpu.buffer(value)
        try gpu.run { $0.kvAppendBatch(key: keyBuffer, value: valueBuffer, items: records, cache: cache, layer: 1, batch: placements.count) }

        var expectedKeys = [Float](repeating: marker, count: layout.elementCount)
        var expectedValues = expectedKeys
        for (row, placement) in placements.enumerated() {
            for head in 0..<layout.headCount {
                let start = layout.offset(slot: placement.slot, layer: 1, head: head, position: placement.position)
                for feature in 0..<layout.headDimension {
                    expectedKeys[start + feature] = key[row * width + head * layout.headDimension + feature]
                    expectedValues[start + feature] = value[row * width + head * layout.headDimension + feature]
                }
            }
        }
        #expect(cache.keys.read(Float.self, count: layout.elementCount) == expectedKeys)
        #expect(cache.values.read(Float.self, count: layout.elementCount) == expectedValues)
        // Slot 0 of the batch path is where the single-token kernel writes: the same bytes.
        let single = try MetalKVCache(layout: try KVLayout(layerCount: 3, headCount: 2, headDimension: 8, capacity: 9, style: style), context: gpu.context)
        single.keys.write([Float](repeating: marker, count: single.layout.elementCount))
        single.values.write([Float](repeating: marker, count: single.layout.elementCount))
        let first = try gpu.buffer(Array(key[width ..< 2 * width]))
        let firstValue = try gpu.buffer(Array(value[width ..< 2 * width]))
        try gpu.run { $0.kvAppend(key: first, value: firstValue, cache: single, layer: 1, position: 0) }
        #expect(single.keys.read(Float.self, count: single.layout.elementCount) == Array(expectedKeys[0 ..< single.layout.elementCount]))
    }

    @Test("gather_rows copies the chosen rows in the order given, repeats included")
    func gatherChosenRows() throws {
        let gpu = try GPU()
        var random = ParityRandom(seed: 21)
        let source = random.floats(7 * 50)
        let chosen = [6, 0, 3, 3, 5]
        let indices = try gpu.context.makeBuffer(length: chosen.count * MemoryLayout<UInt32>.stride)
        indices.write(chosen.map { UInt32($0) })
        let out = try gpu.zeros(chosen.count * 50)
        let sourceBuffer = try gpu.buffer(source)
        try gpu.run { $0.gatherRows(sourceBuffer, sourceRows: 7, rows: indices, count: chosen.count, width: 50, into: out) }
        #expect(out.read(Float.self, count: chosen.count * 50) == chosen.flatMap { Array(source[$0 * 50 ..< ($0 + 1) * 50]) })
    }
}
