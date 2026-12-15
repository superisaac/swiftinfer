// KernelParity for the batch kernels of M13 (Batch.metal, BatchGemv.metal): each one on random data against the CPU function of the
// single-token kernel it extends, applied row by row. Same rules as KernelParity.swift: the kernels run through the `StepEncoder`
// methods the model uses, the weights are random bytes in the file's format, the pass rule is `CaptureTolerance`.
//
// What the CPU functions cannot say is the stronger property that the tests of M13 pin down: that a row of a batch kernel equals the
// single-token kernel's output *bit for bit*. These checks say that the batch kernels are right; `MetalBatchKernelTests` says that
// they are the same arithmetic as the kernels they extend.

import Foundation
import Metal

extension KernelParity {
    /// The batch as the kernels read it.
    private func uploadItems(_ items: [BatchItemRecord]) throws -> MTLBuffer {
        let buffer = try context.makeBuffer(length: max(items.count, 1) * MemoryLayout<BatchItemRecord>.stride)
        buffer.write(items)
        return buffer
    }

    private func rows(of values: [Float], width: Int) -> [[Float]] {
        (0..<values.count / width).map { Array(values[$0 * width ..< ($0 + 1) * width]) }
    }

    /// `embed_row_*_batch`: row `tokens[b]` of a table, decoded, into row `b` of the output.
    public func embedRowBatch(
        type: GGMLType, rows: Int, columns: Int, tokens: [Int], offset: Int = 0, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 0.5)
        let table = try upload(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let items = try uploadItems(tokens.map { BatchItemRecord(token: UInt32($0), slot: 0, position: 0) })
        let out = try empty(floats: tokens.count * columns)
        let step = try encoder()
        try step.embedRows(table, items: items, batch: tokens.count, into: out)
        try step.finish()
        let rowBytes = try required(type.rowByteCount(columns: columns))
        let expected = try tokens.flatMap { token in
            try type.dequantize(row: Array(bytes[token * rowBytes ..< (token + 1) * rowBytes]), columns: columns)
        }
        return result("embed_row_" + suffix(type) + "_batch", "tokens \(tokens) of \(rows) x \(columns), offset \(offset)",
                      expected: expected, actual: out.read(Float.self, count: expected.count))
    }

    /// `rmsnorm_batch`: each of `rows` rows normalized on its own.
    public func rmsNormBatch(count: Int, rows: Int, epsilon: Float = 1e-5, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let x = random.floats(rows * count, scale: 2, offset: 0.3)
        let gamma = random.floats(count, scale: 0.2, offset: 1)
        let weight = try upload(gammaBytes(gamma), type: .f32, rows: 1, columns: count, offset: 32)
        let input = try upload(x)
        let out = try empty(floats: rows * count)
        let step = try encoder()
        step.rmsNormRows(input, weight: weight, into: out, rows: rows, epsilon: epsilon)
        try step.finish()
        let expected = self.rows(of: x, width: count).flatMap { cpuRMSNorm($0, weight: gamma, epsilon: epsilon) }
        return result("rmsnorm_batch", "\(rows) rows of \(count) features", expected: expected,
                      actual: out.read(Float.self, count: rows * count))
    }

    /// `gemv_*_batch`: `rows` dot products of `columns` weights with each of `batch` vectors.
    public func gemvBatch(type: GGMLType, rows: Int, columns: Int, batch: Int, offset: Int = 0, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 1 / Double(columns).squareRoot())
        let x = random.floats(batch * columns)
        let weight = try upload(bytes, type: type, rows: rows, columns: columns, offset: offset)
        let input = try upload(x)
        let out = try empty(floats: batch * rows)
        let step = try encoder()
        try step.gemvBatch(weight, x: input, into: out, batch: batch)
        try step.finish()

        let rowBytes = try required(type.rowByteCount(columns: columns))
        let expected: [Float] = try bytes.withUnsafeBytes { matrix in
            try x.withUnsafeBufferPointer { vectors in
                try (0..<batch).flatMap { item in
                    try (0..<rows).map { row in
                        try type.dot(row: UnsafeRawBufferPointer(rebasing: matrix[row * rowBytes ..< (row + 1) * rowBytes]), columns: columns,
                                     with: UnsafeBufferPointer(rebasing: vectors[item * columns ..< (item + 1) * columns]))
                    }
                }
            }
        }
        return result("gemv_" + suffix(type) + "_batch", "\(batch) vectors, \(rows) rows x \(columns) columns, offset \(offset)",
                      expected: expected, actual: out.read(Float.self, count: batch * rows))
    }

    /// `rope_norm_batch` and `rope_neox_batch`: each row rotated by its own position's angles.
    public func ropeBatch(
        style: RopeStyle, heads: Int, headDimension: Int, rotatedFeatures: Int, positions: [Int], base: Double = 10_000, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let width = heads * headDimension
        let x = random.floats(positions.count * width)
        let angles = positions.map { RopeAngles(position: $0, rotatedFeatures: rotatedFeatures, base: base) }
        let vector = try upload(x)
        let cosines = try upload(angles.flatMap { $0.cosines.map(Float.init) })
        let sines = try upload(angles.flatMap { $0.sines.map(Float.init) })
        let step = try encoder()
        step.ropeBatch(vector, cosines: cosines, sines: sines, headCount: heads, headDimension: headDimension,
                       pairs: rotatedFeatures / 2, style: style, batch: positions.count)
        try step.finish()
        var expected: [Float] = []
        for (row, angle) in zip(rows(of: x, width: width), angles) {
            var rotated = row
            cpuRope(&rotated, angles: angle, headCount: heads, headDimension: headDimension, style: style)
            expected += rotated
        }
        return result("rope_" + style.rawValue + "_batch",
                      "\(heads) heads of \(headDimension), \(rotatedFeatures) rotated, positions \(positions)",
                      expected: expected, actual: vector.read(Float.self, count: x.count))
    }

    /// `kv_append_batch`: each item's key and value into its own slot and position of one layer, in a cache otherwise full of a marker
    /// value. Both stores are compared whole, so a write to the wrong slot, layer, position or store shows as a difference.
    public func kvAppendBatch(
        layers: Int, heads: Int, headDimension: Int, capacity: Int, slots: Int, layer: Int, placements: [(slot: Int, position: Int)],
        style: KVLayoutStyle = .headMajor, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let layout = try KVLayout(layerCount: layers, headCount: heads, headDimension: headDimension, capacity: capacity,
                                  slotCount: slots, style: style)
        let cache = try MetalKVCache(layout: layout, context: context)
        let marker: Float = -7.5
        cache.keys.write([Float](repeating: marker, count: layout.elementCount))
        cache.values.write([Float](repeating: marker, count: layout.elementCount))
        let width = heads * headDimension
        let key = random.floats(placements.count * width)
        let value = random.floats(placements.count * width)
        let items = try uploadItems(placements.map { BatchItemRecord(token: 0, slot: UInt32($0.slot), position: UInt32($0.position)) })
        let step = try encoder()
        step.kvAppendBatch(key: try upload(key), value: try upload(value), items: items, cache: cache, layer: layer, batch: placements.count)
        try step.finish()

        var expectedKeys = [Float](repeating: marker, count: layout.elementCount)
        var expectedValues = expectedKeys
        for (row, placement) in placements.enumerated() {
            for head in 0..<heads {
                let start = layout.offset(slot: placement.slot, layer: layer, head: head, position: placement.position)
                for feature in 0..<headDimension {
                    expectedKeys[start + feature] = key[row * width + head * headDimension + feature]
                    expectedValues[start + feature] = value[row * width + head * headDimension + feature]
                }
            }
        }
        return result("kv_append_batch",
                      "\(slots) slots x \(layers) layers, \(heads) heads of \(headDimension), \(capacity) positions: layer \(layer), \(placements.count) items",
                      expected: expectedKeys + expectedValues,
                      actual: cache.keys.read(Float.self, count: layout.elementCount) + cache.values.read(Float.self, count: layout.elementCount))
    }

    /// `attention_batch`: each item's query over its own slot's first `position + 1` positions. The positions of a slot past the
    /// last one an item of the batch uses hold huge values, and so does everything in a slot that has no item, so a read of
    /// another slot or past `visible` changes the answer. The positions of a slot up to its last item are real, as they are when a
    /// prefill chunk has just appended them: an item must not see the later ones.
    public func attentionBatch(
        layers: Int, kvHeads: Int, queryHeads: Int, headDimension: Int, capacity: Int, slots: Int, layer: Int,
        items placements: [(slot: Int, position: Int)], style: KVLayoutStyle = .headMajor, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let layout = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: headDimension, capacity: capacity,
                                  slotCount: slots, style: style)
        let single = try KVLayout(layerCount: layers, headCount: kvHeads, headDimension: headDimension, capacity: capacity, style: style)
        var keys: [Float] = []
        var values: [Float] = []
        var oracles: [CPUKVCache] = []
        for slot in 0..<slots {
            let used = (placements.filter { $0.slot == slot }.map(\.position).max() ?? -1) + 1
            var oracle = CPUKVCache(layout: single)
            for layerIndex in 0..<layers {
                for position in 0..<used {
                    try oracle.append(layer: layerIndex, position: position,
                                      key: random.floats(kvHeads * headDimension), value: random.floats(kvHeads * headDimension))
                }
            }
            var slotKeys = oracle.keys
            var slotValues = oracle.values
            for layerIndex in 0..<layers {
                for head in 0..<kvHeads {
                    for position in used..<capacity {
                        let start = single.offset(layer: layerIndex, head: head, position: position)
                        for feature in 0..<headDimension {
                            slotKeys[start + feature] = 1e4
                            slotValues[start + feature] = 1e4
                        }
                    }
                }
            }
            keys += slotKeys
            values += slotValues
            oracles.append(oracle)
        }
        let cache = try MetalKVCache(layout: layout, context: context)
        cache.keys.write(keys)
        cache.values.write(values)

        let width = queryHeads * headDimension
        let query = random.floats(placements.count * width)
        let batchItems = try uploadItems(placements.map { BatchItemRecord(token: 0, slot: UInt32($0.slot), position: UInt32($0.position)) })
        let out = try empty(floats: placements.count * width)
        let step = try encoder()
        step.attentionBatch(query: try upload(query), cache: cache, items: batchItems, layer: layer,
                            maxVisible: (placements.map(\.position).max() ?? 0) + 1, queryHeadCount: queryHeads,
                            batch: placements.count, into: out)
        try step.finish()
        let expected = placements.enumerated().flatMap { row, placement in
            cpuAttention(query: Array(query[row * width ..< (row + 1) * width]), cache: oracles[placement.slot], layer: layer,
                         visible: placement.position + 1, queryHeadCount: queryHeads)
        }
        let shape = placements.map { "\($0.slot):\($0.position)" }.joined(separator: " ")
        return result("attention_batch",
                      "\(queryHeads) query and \(kvHeads) KV heads of \(headDimension), \(slots) slots of \(capacity), layer \(layer) of \(layers), items (slot:position) \(shape)",
                      expected: expected, actual: out.read(Float.self, count: expected.count))
    }

    /// `gather_rows`: `count` chosen rows of a matrix, packed. A copy, so it must be exact.
    public func gatherRows(sourceRows: Int, width: Int, rows chosen: [Int], seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let source = random.floats(sourceRows * width)
        let indices = try context.makeBuffer(length: chosen.count * MemoryLayout<UInt32>.stride)
        indices.write(chosen.map { UInt32($0) })
        let out = try empty(floats: chosen.count * width)
        let step = try encoder()
        step.gatherRows(try upload(source), sourceRows: sourceRows, rows: indices, count: chosen.count, width: width, into: out)
        try step.finish()
        let expected = chosen.flatMap { Array(source[$0 * width ..< ($0 + 1) * width]) }
        return result("gather_rows", "rows \(chosen) of \(sourceRows) x \(width)", expected: expected,
                      actual: out.read(Float.self, count: expected.count))
    }

    /// `moe_router_topk_batch`: the softmax and the selection of each of `batch` items. The ids are compared exactly and the
    /// weights within the tolerance.
    public func moeRouterTopKBatch(
        expertCount: Int, usedCount: Int, batch: Int, renormalize: Bool = false, scale: Float = 1, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let logits = random.floats(batch * expertCount, scale: 3)
        let logitsBuffer = try upload(logits)
        let ids = try context.makeBuffer(length: batch * usedCount * MemoryLayout<UInt32>.stride)
        let weights = try empty(floats: batch * usedCount)
        let step = try encoder()
        step.moeRouterTopKBatch(logits: logitsBuffer, ids: ids, idsOffset: 0, weights: weights, weightsOffset: 0,
                                expertCount: expertCount, usedCount: usedCount, renormalize: renormalize, scale: scale, batch: batch)
        try step.finish()
        var expectedIDs: [Float] = []
        var expectedWeights: [Float] = []
        for item in 0..<batch {
            let route = try cpuRoute(layer: 0, logits: Array(logits[item * expertCount ..< (item + 1) * expertCount]),
                                     usedCount: usedCount, renormalize: renormalize, scale: scale)
            expectedIDs += route.expertIDs.map { Float($0) }
            expectedWeights += route.weights
        }
        return result("moe_router_topk_batch",
                      "\(batch) items, \(expertCount) experts, top \(usedCount), renormalize \(renormalize), scale \(scale)",
                      expected: expectedIDs + expectedWeights,
                      actual: ids.read(UInt32.self, count: batch * usedCount).map { Float($0) } + weights.read(Float.self, count: batch * usedCount))
    }

    /// `gemv_*_experts_batch`: the expert of every (item, slot) pair applied to that pair's vector. `perPair` false is the gate and up
    /// projections (one vector per item, shared by its experts), true is the down projection (one vector per pair).
    public func gemvExpertsBatch(
        type: GGMLType, experts: Int, rowsPerExpert: Int, columns: Int, used: Int, batch: Int, perPair: Bool, seed: UInt64 = 1
    ) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let rows = experts * rowsPerExpert
        let bytes = random.matrixBytes(type: type, rows: rows, columns: columns, scale: 1 / Double(columns).squareRoot())
        let vectors = perPair ? batch * used : batch
        let x = random.floats(vectors * columns)
        let ids = (0..<batch * used).map { _ in UInt32(Int(random.uniform() * Double(experts)) % experts) }
        let weight = try upload(bytes, type: type, rows: rows, columns: columns, offset: 0)
        let input = try upload(x)
        let out = try empty(floats: batch * used * rowsPerExpert)
        let idBuffer = try context.makeBuffer(length: ids.count * MemoryLayout<UInt32>.stride)
        idBuffer.write(ids)
        let rowBytes = try required(type.rowByteCount(columns: columns))
        let step = try encoder()
        try step.gemvExpertsBatch(
            weight, x: input, into: out, ids: idBuffer, idsOffset: 0, used: used,
            itemStride: perPair ? used * columns : columns, slotStride: perPair ? columns : 0, slabBytes: rowBytes * rowsPerExpert,
            rowsPerExpert: rowsPerExpert, batch: batch)
        try step.finish()
        let expected: [Float] = try bytes.withUnsafeBytes { matrix in
            try x.withUnsafeBufferPointer { vectorsPointer in
                try (0..<batch * used).flatMap { pair in
                    let vector = perPair ? pair : pair / used
                    return try (0..<rowsPerExpert).map { row in
                        let start = (Int(ids[pair]) * rowsPerExpert + row) * rowBytes
                        return try type.dot(row: UnsafeRawBufferPointer(rebasing: matrix[start ..< start + rowBytes]), columns: columns,
                                            with: UnsafeBufferPointer(rebasing: vectorsPointer[vector * columns ..< (vector + 1) * columns]))
                    }
                }
            }
        }
        return result("gemv_" + suffix(type) + "_experts_batch",
                      "\(batch) items x \(used) experts of \(experts), \(rowsPerExpert) x \(columns), \(perPair ? "a vector per pair" : "a vector per item")",
                      expected: expected, actual: out.read(Float.self, count: expected.count))
    }

    /// `moe_combine_batch`: the weighted sum of each item's selected experts' outputs.
    public func moeCombineBatch(usedCount: Int, count: Int, batch: Int, seed: UInt64 = 1) throws -> ParityResult {
        var random = ParityRandom(seed: seed)
        let outputs = random.floats(batch * usedCount * count)
        let weights = random.floats(batch * usedCount, scale: 0.2)
        let outputsBuffer = try upload(outputs)
        let weightsBuffer = try upload(weights)
        let out = try empty(floats: batch * count)
        let step = try encoder()
        step.moeCombineBatch(expertOutputs: outputsBuffer, weights: weightsBuffer, weightsOffset: 0, usedCount: usedCount,
                             count: count, batch: batch, into: out)
        try step.finish()
        let expected = (0..<batch).flatMap { item in
            (0..<count).map { feature in
                Float((0..<usedCount).reduce(0.0) {
                    $0 + Double(weights[item * usedCount + $1]) * Double(outputs[(item * usedCount + $1) * count + feature])
                })
            }
        }
        return result("moe_combine_batch", "\(batch) items, \(usedCount) experts of \(count) features", expected: expected,
                      actual: out.read(Float.self, count: batch * count))
    }

    // MARK: The standard suite of the batch kernels

    /// Every batch kernel on shapes from SmolLM2 and on ragged ones: batches of 1, 2, 3, 5, 8, 9 and 17 (each of the GEMV's tiles of
    /// 1, 2, 4 and 8 vectors, a ragged tile among them, a tile and one more, and three tiles), rows that are not a multiple of four,
    /// columns that are not a multiple of a simdgroup.
    public func batchSuite() throws -> [ParityResult] {
        var results: [ParityResult] = []
        for type in [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0] {
            results.append(try embedRowBatch(type: type, rows: 100, columns: 576, tokens: [37, 3, 99, 37, 0], offset: 64))
        }
        for (count, rows) in [(576, 5), (1, 3), (33, 4), (4096, 2)] { results.append(try rmsNormBatch(count: count, rows: rows)) }
        for type in [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0] {
            results.append(try gemvBatch(type: type, rows: 576, columns: 576, batch: 9, offset: 96))
            results.append(try gemvBatch(type: type, rows: 7, columns: 64, batch: 3))
        }
        results.append(try gemvBatch(type: .q8_0, rows: 41, columns: 96, batch: 2))
        results.append(try gemvBatch(type: .q8_0, rows: 1536, columns: 576, batch: 17))
        results.append(try gemvBatch(type: .q8_0, rows: 576, columns: 1536, batch: 8))
        results.append(try gemvBatch(type: .q8_0, rows: 49_152, columns: 576, batch: 1))
        results.append(try gemvBatch(type: .q6_K, rows: 1536, columns: 512, batch: 5))
        for style in [RopeStyle.norm, .neox] {
            results.append(try ropeBatch(style: style, heads: 9, headDimension: 64, rotatedFeatures: 64, positions: [1234, 0, 7, 99], base: 100_000))
            results.append(try ropeBatch(style: style, heads: 3, headDimension: 128, rotatedFeatures: 64, positions: [7]))
        }
        results.append(try kvAppendBatch(layers: 3, heads: 3, headDimension: 64, capacity: 70, slots: 3, layer: 2,
                                         placements: [(2, 41), (0, 0), (2, 42), (1, 69), (0, 1)]))
        results.append(try attentionBatch(layers: 2, kvHeads: 3, queryHeads: 9, headDimension: 64, capacity: 512, slots: 3, layer: 1,
                                          items: [(0, 0), (1, 16), (2, 299), (1, 3), (1, 4)]))
        results.append(try gatherRows(sourceRows: 6, width: 576, rows: [4, 0, 5, 2]))
        results.append(try moeRouterTopKBatch(expertCount: 64, usedCount: 8, batch: 5))
        results.append(try moeRouterTopKBatch(expertCount: 4, usedCount: 2, batch: 3, renormalize: true, scale: 3))
        for type in [GGMLType.f32, .f16, .bf16, .q8_0, .q4_0] {
            results.append(try gemvExpertsBatch(type: type, experts: 4, rowsPerExpert: 64, columns: 128, used: 2, batch: 3, perPair: false))
            results.append(try gemvExpertsBatch(type: type, experts: 4, rowsPerExpert: 31, columns: 128, used: 3, batch: 2, perPair: true))
        }
        results.append(try moeCombineBatch(usedCount: 3, count: 576, batch: 4))
        return results
    }
}
