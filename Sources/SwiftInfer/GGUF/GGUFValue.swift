// GGUFValue: one metadata value. GGUF has 13 value types: eight integer widths, two float widths, a boolean,
// a string, and an array of any of those (arrays may nest).
//
// Course: P036. Values are decoded once, at parse time, into this enum, so the rest of the engine never touches
// raw bytes of the metadata section.

public enum GGUFValueType: UInt32, Sendable {
    case uint8 = 0
    case int8 = 1
    case uint16 = 2
    case int16 = 3
    case uint32 = 4
    case int32 = 5
    case float32 = 6
    case bool = 7
    case string = 8
    case array = 9
    case uint64 = 10
    case int64 = 11
    case float64 = 12

    /// The fewest bytes a value of this type takes in the file. A claimed array length is checked against the
    /// bytes that remain divided by this number, so a lie about the length is caught before anything is allocated.
    var minimumByteCount: Int {
        switch self {
        case .uint8, .int8, .bool: return 1
        case .uint16, .int16: return 2
        case .uint32, .int32, .float32: return 4
        case .uint64, .int64, .float64: return 8
        case .string: return 8       // the 64-bit length, with zero characters after it
        case .array: return 12       // element type (4 bytes) and count (8 bytes), with zero elements after them
        }
    }
}

public enum GGUFValue: Equatable, Sendable {
    case uint8(UInt8)
    case int8(Int8)
    case uint16(UInt16)
    case int16(Int16)
    case uint32(UInt32)
    case int32(Int32)
    case uint64(UInt64)
    case int64(Int64)
    case float32(Float)
    case float64(Double)
    case bool(Bool)
    case string(String)
    /// The element type is kept so that an empty array still knows what it is an array of.
    case array(element: GGUFValueType, values: [GGUFValue])

    public var type: GGUFValueType {
        switch self {
        case .uint8: return .uint8
        case .int8: return .int8
        case .uint16: return .uint16
        case .int16: return .int16
        case .uint32: return .uint32
        case .int32: return .int32
        case .uint64: return .uint64
        case .int64: return .int64
        case .float32: return .float32
        case .float64: return .float64
        case .bool: return .bool
        case .string: return .string
        case .array: return .array
        }
    }

    // Typed readers. Each returns nil when the value has a different type, so a caller decides what a missing
    // or mistyped key means for it instead of this file guessing.

    public var string: String? {
        if case .string(let value) = self { return value }
        return nil
    }

    /// Any integer type, when the value fits in an `Int`. Booleans and floats are not integers.
    public var integer: Int? {
        switch self {
        case .uint8(let value): return Int(value)
        case .int8(let value): return Int(value)
        case .uint16(let value): return Int(value)
        case .int16(let value): return Int(value)
        case .uint32(let value): return Int(value)
        case .int32(let value): return Int(value)
        case .uint64(let value): return Int(exactly: value)
        case .int64(let value): return Int(exactly: value)
        default: return nil
        }
    }

    /// A float32 or float64, widened to Double.
    public var float: Double? {
        switch self {
        case .float32(let value): return Double(value)
        case .float64(let value): return value
        default: return nil
        }
    }

    public var boolean: Bool? {
        if case .bool(let value) = self { return value }
        return nil
    }

    public var elements: [GGUFValue]? {
        if case .array(_, let values) = self { return values }
        return nil
    }
}
