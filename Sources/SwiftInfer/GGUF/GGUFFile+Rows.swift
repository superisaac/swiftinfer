// Reading one row of a tensor straight from the mapped file.
//
// A tensor with dims [columns, rows, slabs...] is `rows` consecutive rows of `columns` weights, then the next slab.
// Rows are numbered across slabs, so expert `e` of a 3-D expert tensor [2048, 1024, 64] owns rows e*1024 ..< (e+1)*1024
// (plan C2). Every row has the same size, so a row's position is one multiplication.

extension TensorInfo {
    /// Where row `row` lies inside this tensor's bytes (counted from the tensor's first byte).
    public func byteRange(ofRow row: Int) -> Range<Int> {
        precondition(row >= 0 && row < rows, "row \(row) is outside \(name), which has \(rows) rows")
        return row * rowByteCount ..< (row + 1) * rowByteCount
    }
}

extension GGUFFile {
    /// Runs `body` on the bytes of one row. The pointer is valid only inside `body`.
    public func withRow<Result>(
        _ row: Int, of tensor: TensorInfo, _ body: (UnsafeRawBufferPointer) throws -> Result
    ) rethrows -> Result {
        let range = tensor.byteRange(ofRow: row)
        return try withBytes(of: tensor) { bytes in try body(UnsafeRawBufferPointer(rebasing: bytes[range])) }
    }

    /// One row as Float32 (P032's "dequantize" step).
    public func dequantizeRow(_ row: Int, of tensor: TensorInfo) throws -> [Float] {
        var output = [Float](repeating: 0, count: tensor.columns)
        try withRow(row, of: tensor) { bytes in
            try output.withUnsafeMutableBufferPointer {
                try tensor.type.dequantize(row: bytes, columns: tensor.columns, into: $0)
            }
        }
        return output
    }

    /// One row times `x`, decoded while accumulating (P033's fused form).
    public func dot(row: Int, of tensor: TensorInfo, with x: [Float]) throws -> Float {
        try withRow(row, of: tensor) { bytes in
            try x.withUnsafeBufferPointer { try tensor.type.dot(row: bytes, columns: tensor.columns, with: $0) }
        }
    }
}
