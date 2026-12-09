#!/usr/bin/env bash
# Runs the import checks, then the unit tests. Extra arguments go to `swift test` (for example --filter GGUF).
#
# Why a wrapper: on a Mac with only the Command Line Tools (no Xcode) XCTest is absent, and Swift Testing fails
# with "plugin for module 'TestingMacros' not found" unless the compiler is told where the plugins live
# (plan section 4.1). With Xcode installed the extra flag is unnecessary and is not passed.
#
# Two traps this script closes:
#   - `--filter` matches Swift type and function names, not the display names shown in the output. A filter that
#     matches nothing makes `swift test` print a warning and exit 0, which looks like a pass. Here it is a failure.
#   - Tests that need a real model are skipped when the file is absent. The skip is printed by Swift Testing; this
#     script repeats the count at the end so that a run with everything skipped is not mistaken for a full run.
set -euo pipefail
cd "$(dirname "$0")/.."

scripts/check-imports.sh --self-test
scripts/check-imports.sh

flags=()
clt=/Library/Developer/CommandLineTools
plugins="$clt/usr/lib/swift/host/plugins/testing"
if [[ "$(xcode-select -p 2>/dev/null || true)" == "$clt" && -d "$plugins" ]]; then
    flags=(-Xswiftc -plugin-path -Xswiftc "$plugins")
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
swift test ${flags[@]+"${flags[@]}"} "$@" 2>&1 | tee "$log"

if grep -q "No matching test cases were run" "$log"; then
    echo "error: the filter matched no tests. --filter takes part of a Swift type or function name (try GGUF or MetalContext)." >&2
    exit 1
fi
skipped="$(grep -c "skipped" "$log" || true)"
if [[ "$skipped" -gt 0 ]]; then
    echo "note: $skipped skip message(s) above. Tests that need model files are skipped until scripts/fetch-models.sh has fetched them." >&2
fi
