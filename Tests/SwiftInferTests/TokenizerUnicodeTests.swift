// M3 tests, part 10: the character classes, against llama.cpp's own table.
//
// The pre-tokenizer sorts scalars into letters, numbers, white space and everything else. llama.cpp reads the classes from
// a table generated from UnicodeData.txt (src/unicode-data.cpp: a flag word for each run of scalars, and a fixed white
// space list); this library asks the Swift standard library, whose Unicode data is a different version. The fixture
// Fixtures/llama-unicode-classes.json holds llama.cpp's classes at the commit the tests name (extracted by
// scripts/gen-unicode-class-fixture.py), and this suite compares every scalar with it, with no model, no llama.cpp and no
// network.
//
// Why a direct comparison. The oracle sweep (TokenizerOracleTests) compares token IDs, and a different class changes the
// IDs only where some merge crosses the word edge it moves; in a byte-level vocabulary that is rare outside Latin. The
// classes themselves can be compared exactly.
//
// What may differ, and what may not:
//   white space      exactly equal: a fixed list in llama.cpp, the White_Space property here, stable since Unicode 6.3
//   letters, numbers equal for every scalar that llama.cpp's table has an assignment for. A scalar assigned in a later
//                    Unicode version than the table's is "undefined" there (so it is "everything else") and may be a
//                    letter or a number here. That is Unicode drift. It is a known limitation, measured and printed by
//                    `driftIsOnlyNewCharacters`; a difference anywhere else is a bug in this library.

import Foundation
import Testing
@testable import SwiftInfer

/// llama.cpp's character classes: inclusive scalar ranges for each class, from Fixtures/llama-unicode-classes.json.
struct LlamaClassFixture: Decodable {
    let commit: String
    let sourceSHA256: String
    let normalizationTablesUnicode: String?
    let letters: [[UInt32]]
    let numbers: [[UInt32]]
    let whitespace: [[UInt32]]
    let undefined: [[UInt32]]

    static let fileURL: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("Fixtures").appendingPathComponent("llama-unicode-classes.json")

    static func load() throws -> LlamaClassFixture {
        try JSONDecoder().decode(LlamaClassFixture.self, from: Data(contentsOf: fileURL))
    }

    /// One flag set per scalar value: what llama.cpp says about it.
    struct Flags: OptionSet {
        let rawValue: UInt8
        static let letter = Flags(rawValue: 1)
        static let number = Flags(rawValue: 2)
        static let whitespace = Flags(rawValue: 4)
        static let undefined = Flags(rawValue: 8)
    }

    func table() -> [Flags] {
        var table = [Flags](repeating: [], count: 0x110000)
        func mark(_ ranges: [[UInt32]], _ flag: Flags) {
            for range in ranges {
                for value in Int(range[0])...Int(range[1]) { table[value].insert(flag) }
            }
        }
        mark(letters, .letter)
        mark(numbers, .number)
        mark(whitespace, .whitespace)
        mark(undefined, .undefined)
        return table
    }
}

@Suite("M3 · character classes against llama.cpp's table")
struct TokenizerUnicodeTests {
    /// The Unicode version of llama.cpp's class table at the pinned commit (see `fixtureFacts`).
    static let tableVersion = (major: 15, minor: 1)

    /// Every Unicode scalar: all code points but the surrogates.
    static let scalars: [Unicode.Scalar] = (0...0x10FFFF).compactMap { Unicode.Scalar(UInt32($0)) }

    @Test("the fixture is llama.cpp's table at the pinned commit, and it is Unicode 15.1 data")
    func fixtureFacts() throws {
        let fixture = try LlamaClassFixture.load()
        #expect(fixture.commit.hasPrefix("1579b0254"))
        #expect(fixture.sourceSHA256.count == 64)
        let table = fixture.table()
        // What the table is a table of. If a regenerated fixture changes these, the notes on drift (the guide and the plan)
        // must be revisited.
        #expect(table[0x2EBF0].contains(.letter), "CJK Extension I is Unicode 15.1")
        #expect(table[0x1C89].contains(.undefined), "Cyrillic Tje is Unicode 16.0, so the table predates it")
        #expect(table[0x10D40].contains(.undefined), "Garay digit zero is Unicode 16.0")
        #expect(table[0x61].contains(.letter) && table[0x31].contains(.number) && table[0x20].contains(.whitespace))
        // Sizes: 25 white space scalars, and the three classes never overlap.
        #expect(table.filter { $0.contains(.whitespace) }.count == 25)
        #expect(table.allSatisfy { $0.intersection([.letter, .number, .whitespace, .undefined]).rawValue.nonzeroBitCount <= 1 })
        #expect(Self.scalars.count == 1_112_064)
    }

    @Test("white space: the same 25 scalars")
    func whitespaceIsIdentical() throws {
        let table = try LlamaClassFixture.load().table()
        var differing: [UInt32] = []
        for scalar in Self.scalars {
            let ours = PreTokenizer.classify(scalar) == .whitespace
            if ours != table[Int(scalar.value)].contains(.whitespace) { differing.append(scalar.value) }
        }
        #expect(differing.isEmpty, "white space differs at \(differing.prefix(10).map { String($0, radix: 16, uppercase: true) })")
    }

    @Test("letters and numbers agree wherever llama.cpp's table has an assignment; the rest is characters newer than the table")
    func driftIsOnlyNewCharacters() throws {
        let table = try LlamaClassFixture.load().table()
        var drift: [(scalar: Unicode.Scalar, ours: PreTokenizer.ScalarClass)] = []
        var bugs: [String] = []
        for scalar in Self.scalars {
            let flags = table[Int(scalar.value)]
            let theirs: PreTokenizer.ScalarClass =
                flags.contains(.whitespace) ? .whitespace : flags.contains(.letter) ? .letter : flags.contains(.number) ? .number : .other
            let ours = PreTokenizer.classify(scalar)
            if ours == theirs { continue }
            let name = "U+\(String(scalar.value, radix: 16, uppercase: true))"
            if flags.contains(.undefined), let age = scalar.properties.age, (age.major, age.minor) > Self.tableVersion {
                // Unassigned in the table, and assigned in a Unicode version after the table's: drift, not a bug.
                drift.append((scalar, ours))
            } else {
                bugs.append("\(name): ours \(ours), llama.cpp \(theirs), assigned in Unicode \(scalar.properties.age.map { "\($0.major).\($0.minor)" } ?? "never")")
            }
        }
        #expect(bugs.isEmpty, "classes differ on scalars the table knows: \(bugs.prefix(10))")

        // Report the drift. It is expected to be new letters and numbers only: a scalar that is "other" in both is no difference.
        let letters = drift.filter { $0.ours == .letter }.count
        let numbers = drift.filter { $0.ours == .number }.count
        #expect(letters + numbers == drift.count, "a scalar the table does not know came out as \(drift.first { $0.ours == .whitespace || $0.ours == .other }.map { "\($0)" } ?? "?")")
        let examples = drift.prefix(6).map { "U+\(String($0.scalar.value, radix: 16, uppercase: true)) (\($0.ours))" }.joined(separator: ", ")
        // The Unicode version of this Swift's standard library: the newest "age" of any scalar.
        let newest = Self.scalars.compactMap { $0.properties.age }.max { ($0.major, $0.minor) < ($1.major, $1.minor) }
        print("character classes: Swift's Unicode data is version \(newest.map { "\($0.major).\($0.minor)" } ?? "?"), llama.cpp's table is \(Self.tableVersion.major).\(Self.tableVersion.minor); "
            + "\(drift.count) scalars are letters or numbers here and unassigned there (\(letters) letters, \(numbers) numbers); first: \(examples)")
        #expect((newest?.major ?? 0, newest?.minor ?? 0) >= Self.tableVersion, "Swift's Unicode data is older than the table: drift would run the other way")
    }

    @Test("known limitation: after two spaces, a number newer than llama.cpp's table splits SmolLM2's text differently",
          .enabled(if: ModelFiles.isAvailable(.smolLM2Q8), ModelFiles.hint(.smolLM2Q8)))
    func newNumberAfterTwoSpaces() throws {
        let tokenizer = try LoadedTokenizers.tokenizer(.smolLM2Q8)
        // U+10D40 GARAY DIGIT ZERO is Unicode 16.0; llama.cpp's table (15.1) does not know it, so there it is not a number.
        //   llama.cpp:  the first stage does not cut before the digit; the second cuts "  d" into " " and " d": Ġ Ġ <digit bytes>
        //   here:       the first stage cuts "  " | "d"; the piece "  " is one word, one token ĠĠ (ID 256), then <digit bytes>
        let text = "  \u{10D40}"
        let llamaCpp = [216, 216, 187, 234, 130, 218]       // from llama-tokenize, build 12977 (commit 1579b0254)
        let ours = try tokenizer.encode(text, addSpecial: false)
        if PreTokenizer.classify("\u{10D40}") == .number {
            #expect(ours == [256, 187, 234, 130, 218])
        } else {
            #expect(ours == llamaCpp, "this Swift's Unicode data predates 16.0, so there is nothing to differ")
        }
        #expect(tokenizer.vocabulary.texts[216] == "\u{120}" && tokenizer.vocabulary.texts[256] == "\u{120}\u{120}")
        #expect(try tokenizer.decodeBytes(ours) == Array(text.utf8))
        // An ASCII digit is unaffected: both agree that it is a number.
        #expect(try tokenizer.encode("  0", addSpecial: false) == [256, 32])
    }
}
