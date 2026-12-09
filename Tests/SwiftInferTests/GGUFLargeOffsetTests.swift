// M1 tests, part 3: offsets above 4 GiB (plan section 8, layer 1c).
//
// A 32-bit offset or size anywhere between the directory and the data would still pass every test on a 138 MB model
// and then silently read the wrong weights from a 7 GB one. The file below is sparse, so it costs a few kilobytes of
// disk but has a tensor whose absolute offset is above 2^32.
//
// This is the CPU half of layer 1c. The GPU half (a buffer bound to the mapping at such an offset) needs the
// weight store and arrives with M5.

import Foundation
import Testing
@testable import SwiftInfer

@Suite("M1 · GGUF reader: offsets above 4 GiB")
struct GGUFLargeOffsetTests {
    @Test("a tensor above 4 GiB is placed and read correctly (keeping 32 bits of its offset would land on the decoy)")
    func tensorAboveFourGiB() throws {
        let fourGiB: UInt64 = 1 << 32
        let decoyOffset: UInt64 = 4096
        // The real tensor sits exactly 4 GiB after the decoy. A reader that kept only the low 32 bits of the offset
        // would put the real tensor on top of the decoy: reported as an overlap, or, without that check, read as the
        // decoy's bytes. Either way this test fails instead of passing by luck (checked by planting that bug on purpose).
        let realOffset = fourGiB + decoyOffset
        let decoy = [UInt8](repeating: 0xAA, count: 128)
        let real = (0..<128).map { UInt8(truncatingIfNeeded: 0x10 &+ $0) }

        var builder = GGUFBuilder()
        var decoyTensor = TensorSpec("decoy.weight", dims: [32], type: .f32, offset: decoyOffset)
        decoyTensor.data = decoy
        var realTensor = TensorSpec("real.weight", dims: [32], type: .f32, offset: realOffset)
        realTensor.data = real
        builder.tensors = [decoyTensor, realTensor]
        let image = builder.build()
        #expect(image.totalSize == image.dataStart + Int(realOffset) + 128)
        #expect(image.totalSize > Int(fourGiB))

        try TestFiles.withTemporaryDirectory { directory in
            let url = directory.appendingPathComponent("sparse.gguf")
            try image.writeSparse(to: url)

            // The point of the sparse file is that it does not use 4 GiB of disk. Check, so a file system without
            // sparse files shows up here instead of silently filling the disk.
            var status = stat()
            #expect(stat(url.path, &status) == 0)
            #expect(Int(status.st_size) == image.totalSize)
            #expect(Int(status.st_blocks) * 512 < 16 << 20, "allocated \(status.st_blocks * 512) bytes: the file is not sparse")

            let file = try GGUFFile(path: url.path)
            #expect(file.file.count == image.totalSize)
            let tensor = try #require(file.tensor(named: "real.weight"))
            #expect(tensor.offset == image.dataStart + Int(realOffset))
            #expect(tensor.offset > Int(UInt32.max))
            #expect(tensor.end == file.file.count)
            #expect(file.withBytes(of: tensor) { Array($0) } == real)

            let other = try #require(file.tensor(named: "decoy.weight"))
            #expect(file.withBytes(of: other) { Array($0) } == decoy)
            #expect(file.trailingByteCount == 0)
        }
    }

    @Test("a tensor that claims to end past a 4 GiB file is rejected, not read")
    func claimBeyondTheFile() throws {
        var builder = GGUFBuilder()
        var tensor = TensorSpec("lying.weight", dims: [32], type: .f32, offset: 1 << 32)
        tensor.dataByteCount = 0                      // the directory points at 4 GiB, but no such data was written
        builder.tensors = [tensor]
        #expect(TestFiles.failure(of: builder.build().bytes)?.caseName == "tensorOutOfRange")
    }
}
