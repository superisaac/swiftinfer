// TensorInfo: one entry of the tensor directory, after validation.
//
// Course: P036 and P002. By the time a TensorInfo exists, its byte range has been proven to lie inside the file and
// not to overlap any other tensor, so `offset` and `byteCount` can be used without further checks.

public struct TensorInfo: Equatable, Sendable {
    public let name: String
    /// The sizes exactly as stored. `dims[0]` is the contiguous dimension, the columns of one row (plan C1):
    /// `attn_k` with dims `[576, 192]` is 192 rows of 576 weights. Memory order equals the course's `[out, in]` layout.
    public let dims: [Int]
    public let type: GGMLType
    /// Absolute position of the first byte in the file (the data section start plus the stored offset).
    public let offset: Int
    /// Total size in bytes.
    public let byteCount: Int
    public let elementCount: Int

    /// Where the last byte ends: `offset + byteCount`.
    public var end: Int { offset + byteCount }

    public var columns: Int { dims[0] }

    /// Rows across all slabs. A 2-D tensor has `dims[1]` rows. A 3-D expert tensor such as `[2048, 1024, 64]` has
    /// 1024 × 64 rows, and expert `e` is the contiguous run of 1024 rows starting at row `e × 1024` (plan C2).
    public var rows: Int { elementCount / columns }

    public var rowByteCount: Int { byteCount / rows }

    /// The 2-D view of one expert of a 3-D tensor (plan C2): for `ffn_gate_exps.weight` with dims `[2048, 1024, 64]`,
    /// expert `e` is a `[2048, 1024]` matrix that starts `e × 1024` rows after the first. Every row has the same byte count,
    /// so the slab is one multiplication and a smaller `TensorInfo`; no byte moves.
    public func expertSlab(_ expert: Int) -> TensorInfo {
        precondition(dims.count == 3, "\(name) is not a 3-D expert tensor")
        precondition(expert >= 0 && expert < dims[2], "expert \(expert) is outside \(name), which has \(dims[2])")
        let rowsPerSlab = dims[1]
        let slabBytes = rowsPerSlab * rowByteCount
        return TensorInfo(
            name: name, dims: [dims[0], rowsPerSlab], type: type, offset: offset + expert * slabBytes,
            byteCount: slabBytes, elementCount: rowsPerSlab * dims[0])
    }
}
