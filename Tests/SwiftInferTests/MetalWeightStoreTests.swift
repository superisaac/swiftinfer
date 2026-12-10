// M5 tests, part 2: the weight store, and the GPU half of verification layer 1c (offsets above 4 GiB).
//
// The CPU half is in GGUFLargeOffsetTests (M1). A 32-bit offset anywhere between the directory and a kernel would pass every test on
// a 138 MB model and read the wrong weights from a 7 GB one (plan risk R7). The files below are sparse: they cost a few kilobytes of
// disk and hold a tensor, or a row, whose address is above 2^32. A kernel that kept only 32 bits of the address would read the zeros
// of the hole instead, so the answer would be zero and not the row's.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

/// The device must be able to hold a buffer of more than 5 GiB: the sparse files below are mapped whole, as a model file is.
private let deviceHoldsLargeBuffers: Bool = (MTLCreateSystemDefaultDevice()?.maxBufferLength ?? 0) > 5 << 30

@Suite("M5 · The weight store: the model file as a GPU buffer")
struct MetalWeightStoreTests {
    @Test("the buffer is the file's own pages, with no copy, and its length is the file size rounded up to a whole page")
    func zeroCopy() throws {
        let file = try TinyModel(TinyModelSpec(matrixType: .q8_0)).file()
        let store = try WeightStore(file: file, context: try MetalContext())
        let page = Int(getpagesize())
        #expect(store.buffer.contents() == UnsafeMutableRawPointer(mutating: file.file.baseAddress), "the buffer wraps the mapping")
        #expect(store.mappedBytes == (file.file.count + page - 1) / page * page)
        #expect(store.mappedBytes >= file.file.count && store.mappedBytes - file.file.count < page)
        #expect(store.buffer.storageMode == .shared && store.buffer.hazardTrackingMode == .untracked)
    }

    @Test("every tensor binds with its own offset, format and shape, and the GPU reads the bytes that the file holds",
          arguments: [GGMLType.f32, .f16, .q8_0])
    func bindingsReadTheFile(_ type: GGMLType) throws {
        let model = TinyModel(TinyModelSpec(matrixType: type, seed: 4))
        let file = try model.file()
        let gpu = try GPU()
        let store = try WeightStore(file: file, context: gpu.context)
        for tensor in file.tensors {
            let binding = store.binding(tensor)
            #expect(binding.offset == tensor.offset && binding.type == tensor.type, "\(tensor.name)")
            #expect(binding.rows == tensor.rows && binding.columns == tensor.columns, "\(tensor.name)")
            #expect(binding.buffer === store.buffer)
        }

        // One row of the embedding table, exactly as the CPU decodes it.
        let embedding = try #require(file.tensor(named: "token_embd.weight"))
        let row = try gpu.zeros(embedding.columns)
        try gpu.run { try $0.embedRow(store.binding(embedding), token: 7, into: row) }
        #expect(row.read(Float.self, count: embedding.columns) == (try file.dequantizeRow(7, of: embedding)))

        // A weight matrix of the first block, against the CPU's product with the same vector.
        let query = try #require(file.tensor(named: "blk.0.attn_q.weight"))
        let x = (0..<query.columns).map { Float($0 % 5) - 2 }
        let input = try gpu.buffer(x)
        let out = try gpu.zeros(query.rows)
        try gpu.run { try $0.gemv(store.binding(query), x: input, into: out) }
        let expected = try cpuGEMV(query, in: file, x: x)
        #expect(out.read(Float.self, count: query.rows).maxDifference(from: expected) < 1e-4)

        // A norm vector is an F32 tensor of one row.
        let norm = try store.binding(named: "output_norm.weight")
        #expect(norm.type == .f32 && norm.rows == 1 && norm.columns == model.spec.embedding)
    }

    @Test("a tensor name that the file does not have is a typed error")
    func unknownTensor() throws {
        let store = try WeightStore(file: try TinyModel(TinyModelSpec()).file(), context: try MetalContext())
        do {
            _ = try store.binding(named: "blk.99.attn_q.weight")
            Issue.record("the file has no such tensor")
        } catch let error as MetalError {
            guard case .invalidArgument(let reason) = error else { Issue.record("wrong error: \(error)"); return }
            #expect(reason.contains("blk.99.attn_q.weight"))
        }
    }

    @Test("a file longer than the device's largest buffer is refused with a typed error before anything is mapped to the GPU")
    func fileLargerThanTheDevice() throws {
        let context = try MetalContext()
        // A sparse file of one byte more than the device allows: the directory and a few bytes of data, then a hole.
        let limit = UInt64(context.device.maxBufferLength)
        var builder = GGUFBuilder()
        var tensor = TensorSpec("big.weight", dims: [32], type: .f32, offset: limit)
        tensor.data = [UInt8](repeating: 1, count: 128)
        builder.tensors = [tensor]
        let image = builder.build()
        try TestFiles.withTemporaryDirectory { directory -> Void in
            let url = directory.appendingPathComponent("huge.gguf")
            try image.writeSparse(to: url)
            let file = try GGUFFile(path: url.path)
            #expect(file.file.count > Int(limit))
            do {
                _ = try WeightStore(file: file, context: context)
                Issue.record("a buffer of \(file.file.count) bytes is more than the device's \(limit)")
            } catch let error as MetalError {
                guard case .allocationFailed(let bytes) = error else { Issue.record("wrong error: \(error)"); return }
                #expect(bytes >= file.file.count)
            }
        }
    }

    // MARK: Offsets above 4 GiB

    @Test("GPU half of layer 1c: a tensor above 4 GiB is read at its true address, not at the address modulo 2^32",
          .enabled(if: deviceHoldsLargeBuffers, "the device cannot hold a buffer of more than 5 GiB"))
    func tensorAboveFourGiB() throws {
        let fourGiB: UInt64 = 1 << 32
        let columns = 96, rows = 6
        var random = SplitMix64(seed: 77)
        func tensor(_ name: String, offset: UInt64) -> TensorSpec {
            var spec = TensorSpec(name, dims: [UInt64(columns), UInt64(rows)], type: .q8_0, offset: offset)
            spec.data = QuantReference.encodeQ8_0(random.gaussianVector(count: rows * columns, scale: 0.5)).bytes
            return spec
        }
        // The real tensor sits exactly 4 GiB after the decoy, so keeping 32 bits of its address would read the decoy.
        let decoyOffset: UInt64 = 4096
        var builder = GGUFBuilder()
        builder.tensors = [tensor("decoy.weight", offset: decoyOffset), tensor("real.weight", offset: fourGiB + decoyOffset)]
        let image = builder.build()
        #expect(image.totalSize > Int(fourGiB))

        try TestFiles.withTemporaryDirectory { directory -> Void in
            let url = directory.appendingPathComponent("sparse.gguf")
            try image.writeSparse(to: url)
            let file = try GGUFFile(path: url.path)
            let gpu = try GPU()
            let store = try WeightStore(file: file, context: gpu.context)
            let real = try #require(file.tensor(named: "real.weight"))
            let decoy = try #require(file.tensor(named: "decoy.weight"))
            #expect(real.offset > Int(UInt32.max) && store.binding(real).offset == real.offset)

            let x = (0..<columns).map { Float($0 % 7) - 3 }
            let input = try gpu.buffer(x)
            func product(_ tensor: TensorInfo) throws -> [Float] {
                let out = try gpu.zeros(rows)
                try gpu.run { try $0.gemv(store.binding(tensor), x: input, into: out) }
                return out.read(Float.self, count: rows)
            }
            let onTheGPU = try product(real)
            #expect(onTheGPU.maxDifference(from: try cpuGEMV(real, in: file, x: x)) < 1e-4, "the real tensor, read on the GPU")
            #expect(onTheGPU.maxDifference(from: try product(decoy)) > 0.1, "the decoy answers differently, so a wrapped address would be seen")

            let out = try gpu.zeros(columns)
            try gpu.run { try $0.embedRow(store.binding(real), token: 5, into: out) }
            #expect(out.read(Float.self, count: columns) == (try file.dequantizeRow(5, of: real)))
        }
    }

    @Test("R7 · inside a kernel, the address of a row is computed in 64 bits: row 2,050,000 of a 4.6 GB table, in the embedding and in the product",
          .enabled(if: deviceHoldsLargeBuffers, "the device cannot hold a buffer of more than 5 GiB"))
    func rowAddressAboveFourGiB() throws {
        // 2,100,000 rows of 2,048 Q8_0 weights are 2,176 bytes each: 4.57 GB, a table no model here has, in which the last rows
        // start above 2^32. The file is a hole except for one row, so the kernels read zeros everywhere else; a kernel that
        // computed the row's address in 32 bits would read zeros there too, and the answer would be 0 instead of the row's.
        let columns = 2048, rows = 2_100_000, token = 2_050_000
        let rowBytes = columns / 32 * 34
        #expect(UInt64(token) * UInt64(rowBytes) > UInt64(UInt32.max), "the row starts above 4 GiB")

        var random = SplitMix64(seed: 5)
        let row = QuantReference.encodeQ8_0(random.gaussianVector(count: columns, scale: 0.5)).bytes
        var builder = GGUFBuilder()
        var tensor = TensorSpec("big.weight", dims: [UInt64(columns), UInt64(rows)], type: .q8_0)
        tensor.dataByteCount = 0
        builder.tensors = [tensor]
        let image = builder.build()
        let total = image.dataStart + rows * rowBytes

        try TestFiles.withTemporaryDirectory { directory -> Void in
            let url = directory.appendingPathComponent("table.gguf")
            FileManager.default.createFile(atPath: url.path, contents: nil)
            let handle = try FileHandle(forWritingTo: url)
            try handle.write(contentsOf: Data(image.head))
            try handle.seek(toOffset: UInt64(image.dataStart + token * rowBytes))
            try handle.write(contentsOf: Data(row))
            try handle.truncate(atOffset: UInt64(total))
            try handle.close()

            let file = try GGUFFile(path: url.path)
            let table = try #require(file.tensor(named: "big.weight"))
            #expect(table.rows == rows && table.end == total)
            let gpu = try GPU()
            let store = try WeightStore(file: file, context: gpu.context)

            let expected = try file.dequantizeRow(token, of: table)
            #expect(expected.contains { abs($0) > 0.1 }, "the row has to be far from zero for the test to mean anything")
            let out = try gpu.zeros(columns)
            try gpu.run { try $0.embedRow(store.binding(table), token: token, into: out) }
            #expect(out.read(Float.self, count: columns) == expected, "embed_row_q8_0 at row \(token)")

            // The product reads every row (the zeros of the hole produce zeros), and row `token` produces the row's dot product.
            let x = (0..<columns).map { Float($0 % 5) - 2 }
            let input = try gpu.buffer(x)
            let products = try gpu.zeros(rows)
            try gpu.run { try $0.gemv(store.binding(table), x: input, into: products) }
            let result = products.read(Float.self, count: rows)
            let wanted = try GGMLType.q8_0.dot(row: row, columns: columns, with: x)
            #expect(abs(wanted) > 0.1)
            #expect(abs(result[token] - wanted) < 1e-3, "gemv_q8_0 at row \(token): \(result[token]) against \(wanted)")
            #expect(result.enumerated().allSatisfy { $0.offset == token || $0.element == 0 }, "every other row is a hole")
        }
    }
}
