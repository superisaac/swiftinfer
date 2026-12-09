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
}
