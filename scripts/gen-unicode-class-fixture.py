#!/usr/bin/env python3
"""Extracts llama.cpp's character classes into a small fixture for the tests.

    python3 -I scripts/gen-unicode-class-fixture.py UNICODE_DATA_CPP [--output FILE] [--commit SHA]

UNICODE_DATA_CPP is llama.cpp's generated `src/unicode-data.cpp`, downloaded at the commit the tests name, for example

    https://raw.githubusercontent.com/ggml-org/llama.cpp/<commit>/src/unicode-data.cpp

Save it in a directory of its own and pass its path: the file is untrusted text, read here with regular expressions
and never executed or compiled.

The pre-tokenizer (plan section 7.3) tells four kinds of scalar apart: letters (\\p{L}), numbers (\\p{N}), white space
(\\s) and everything else. llama.cpp takes them from two tables in that file: `unicode_ranges_flags`, generated from
UnicodeData.txt (a flag word for each run of scalars; bit 0x4 is a letter, 0x2 a number, 0x1 "undefined", that is
unassigned), and `unicode_set_whitespace`, a fixed list. This script turns them into inclusive ranges:

    letters, numbers, whitespace, undefined

TokenizerUnicodeTests compares them, scalar by scalar, with the Unicode data of the Swift standard library. The test
needs only the fixture, not this script, llama.cpp or the network.

Only the Python standard library is used, and this file is ASCII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = "Tests/SwiftInferTests/Fixtures/llama-unicode-classes.json"
DEFAULT_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"

MAX_CODEPOINTS = 0x110000
FLAG_UNDEFINED = 0x0001
FLAG_NUMBER = 0x0002
FLAG_LETTER = 0x0004

ENTRY = re.compile(r"^\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\},$")
SCALAR = re.compile(r"^0x([0-9A-Fa-f]+),$")


def block(lines: list[str], opening: str) -> list[str]:
    """The lines between the line containing `opening` and the next line that is exactly `};`."""
    starts = [i for i, line in enumerate(lines) if opening in line]
    if len(starts) != 1:
        sys.exit(f"expected exactly one line containing {opening!r}, found {len(starts)}")
    body: list[str] = []
    for line in lines[starts[0] + 1 :]:
        if line.strip() == "};":
            return body
        body.append(line.strip())
    sys.exit(f"the block after {opening!r} is not closed")


def merge(ranges: list[tuple[int, int]]) -> list[list[int]]:
    """Inclusive ranges, sorted, with touching neighbours joined."""
    merged: list[list[int]] = []
    for first, last in sorted(ranges):
        if merged and first == merged[-1][1] + 1:
            merged[-1][1] = last
        else:
            merged.append([first, last])
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("table", help="llama.cpp's src/unicode-data.cpp")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--commit", default=DEFAULT_COMMIT, help="the llama.cpp commit the file was taken from")
    args = parser.parse_args()

    raw = Path(args.table).read_bytes()
    text = raw.decode("utf-8")
    # split("\n"), not splitlines(): the latter also splits on U+2028 and friends.
    lines = text.split("\n")

    # unicode_ranges_flags: {start, flags}; a run lasts until the next start; the last entry is the end marker.
    entries: list[tuple[int, int]] = []
    for line in block(lines, "unicode_ranges_flags = {"):
        match = ENTRY.match(line)
        if not match:
            sys.exit(f"unexpected line in unicode_ranges_flags: {line!r}")
        entries.append((int(match.group(1), 16), int(match.group(2), 16)))
    if entries[0][0] != 0 or entries[-1] != (MAX_CODEPOINTS, 0):
        sys.exit("the flags table does not run from U+0000 to the end marker 0x110000")
    if any(a[0] >= b[0] for a, b in zip(entries, entries[1:])):
        sys.exit("the starts of the flags table are not increasing")

    runs: dict[str, list[tuple[int, int]]] = {"letters": [], "numbers": [], "undefined": []}
    for (start, flags), (following, _) in zip(entries, entries[1:]):
        last = following - 1
        if flags & FLAG_LETTER:
            runs["letters"].append((start, last))
        if flags & FLAG_NUMBER:
            runs["numbers"].append((start, last))
        if flags & FLAG_UNDEFINED:
            runs["undefined"].append((start, last))

    whitespace: list[tuple[int, int]] = []
    for line in block(lines, "unicode_set_whitespace = {"):
        match = SCALAR.match(line)
        if not match:
            sys.exit(f"unexpected line in unicode_set_whitespace: {line!r}")
        value = int(match.group(1), 16)
        whitespace.append((value, value))

    normalization = re.search(r"Canonical normalization tables: Unicode ([0-9]+(?:\.[0-9]+)*)", text)

    result = {
        "source": "llama.cpp src/unicode-data.cpp",
        "commit": args.commit,
        "sourceSHA256": hashlib.sha256(raw).hexdigest(),
        # The Unicode version of the file's *normalization* tables (a different part of the file than the classes).
        "normalizationTablesUnicode": normalization.group(1) if normalization else None,
        "note": "inclusive ranges of scalars; undefined means unassigned (Cn); surrogates are in no list",
        "letters": merge(runs["letters"]),
        "numbers": merge(runs["numbers"]),
        "whitespace": merge(whitespace),
        "undefined": merge(runs["undefined"]),
    }

    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("{\n")
        keys = list(result)
        for index, key in enumerate(keys):
            handle.write(f"  {json.dumps(key)}: {json.dumps(result[key], separators=(',', ':'))}")
            handle.write(",\n" if index + 1 < len(keys) else "\n")
        handle.write("}\n")

    counts = {k: sum(last - first + 1 for first, last in result[k]) for k in ("letters", "numbers", "whitespace", "undefined")}
    print(f"wrote {output}: {counts}, normalization tables Unicode {result['normalizationTablesUnicode']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
