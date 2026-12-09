// Small text helpers shared by the command-line reports (`metal-info`, `inspect`).

import Foundation

/// 1234567 becomes "1,234,567".
func groupedDigits(_ value: Int) -> String {
    var reversed = ""
    for (position, digit) in String(value.magnitude).reversed().enumerated() {
        if position > 0 && position % 3 == 0 { reversed.append(",") }
        reversed.append(digit)
    }
    return (value < 0 ? "-" : "") + String(reversed.reversed())
}

/// 144811360 becomes "138.1 MiB" (binary units, one decimal). Sizes under 1 KiB print as exact bytes.
func formatByteCount(_ bytes: Int) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"]
    var value = Double(bytes)
    var unit = 0
    while value >= 1024 && unit < units.count - 1 {
        value /= 1024
        unit += 1
    }
    return unit == 0 ? "\(bytes) B" : String(format: "%.1f", value) + " " + units[unit]
}
