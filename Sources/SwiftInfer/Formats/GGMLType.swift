// GGMLType: the element formats a GGUF tensor can use, with the two numbers every format has:
// how many weights share one block, and how many bytes one block takes.
//
// Course: P029 to P034 (quantization). M1 needs only the sizes, to compute how many bytes a tensor occupies and to
// check that the file is long enough. M2 adds decoding and dot products for the formats the target models use.
//
// Where the numbers come from (checked 2026-12-09, plan sections 4.2 and 4.3):
//   - the type ids are `enum ggml_type` in ggml.h (GGML_TYPE_COUNT = 44);
//   - the block sizes are `sizeof` of each block struct, from compiling the real ggml-common.h.
// Ids 4, 5, 31 to 33 and 36 to 38 were removed upstream. A file that uses one is rejected, never guessed at.

public enum GGMLType: UInt32, CaseIterable, Sendable {
    case f32 = 0
    case f16 = 1
    case q4_0 = 2
    case q4_1 = 3
    case q5_0 = 6
    case q5_1 = 7
    case q8_0 = 8
    case q8_1 = 9
    case q2_K = 10
    case q3_K = 11
    case q4_K = 12
    case q5_K = 13
    case q6_K = 14
    case q8_K = 15
    case iq2_XXS = 16
    case iq2_XS = 17
    case iq3_XXS = 18
    case iq1_S = 19
    case iq4_NL = 20
    case iq3_S = 21
    case iq2_S = 22
    case iq4_XS = 23
    case i8 = 24
    case i16 = 25
    case i32 = 26
    case i64 = 27
    case f64 = 28
    case iq1_M = 29
    case bf16 = 30
    case tq1_0 = 34
    case tq2_0 = 35
    case mxfp4 = 39
    case nvfp4 = 40
    case q1_0 = 41
    case q2_0 = 42
    case f8_e4m3 = 43

    /// The name llama.cpp prints, for example "Q8_0" or "IQ2_XXS". The Swift case names are these, lowercased
    /// where the C names are capital, so upper-casing the case name gives exactly that.
    public var name: String { String(describing: self).uppercased() }

    /// How many weights one block holds. 1 for the plain number formats.
    public var blockSize: Int {
        switch self {
        case .f32, .f16, .bf16, .f64, .i8, .i16, .i32, .i64, .f8_e4m3:
            return 1
        case .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .mxfp4, .iq4_NL:
            return 32
        case .q2_0, .nvfp4:
            return 64
        case .q1_0:
            return 128
        case .q2_K, .q3_K, .q4_K, .q5_K, .q6_K, .q8_K,
             .iq2_XXS, .iq2_XS, .iq3_XXS, .iq1_S, .iq3_S, .iq2_S, .iq4_XS, .iq1_M, .tq1_0, .tq2_0:
            return 256
        }
    }

    /// How many bytes one block takes in the file.
    public var bytesPerBlock: Int {
        switch self {
        case .f32, .i32: return 4
        case .f16, .bf16, .i16: return 2
        case .f64, .i64: return 8
        case .i8, .f8_e4m3: return 1
        case .q4_0, .iq4_NL, .q2_0, .q1_0: return 18
        case .q4_1: return 20
        case .q5_0: return 22
        case .q5_1: return 24
        case .q8_0: return 34
        case .q8_1, .nvfp4: return 36
        case .mxfp4: return 17
        case .q2_K: return 84
        case .q3_K, .iq3_S: return 110
        case .q4_K: return 144
        case .q5_K: return 176
        case .q6_K: return 210
        case .q8_K: return 292
        case .iq2_XXS, .tq2_0: return 66
        case .iq2_XS: return 74
        case .iq2_S: return 82
        case .iq3_XXS: return 98
        case .iq1_S: return 50
        case .iq1_M: return 56
        case .iq4_XS: return 136
        case .tq1_0: return 54
        }
    }

    /// Bytes in one row of `columns` weights, or nil if `columns` is not a whole number of blocks
    /// (or the size does not fit in an Int). Rows never straddle blocks, so this is exact.
    public func rowByteCount(columns: Int) -> Int? {
        guard columns > 0, columns % blockSize == 0 else { return nil }
        let (bytes, overflow) = (columns / blockSize).multipliedReportingOverflow(by: bytesPerBlock)
        return overflow ? nil : bytes
    }
}
