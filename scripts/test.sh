#!/usr/bin/env bash
# Runs the import checks, then the unit tests. Extra arguments go to `swift test` (for example --filter M0).
#
# Why a wrapper: on a Mac with only the Command Line Tools (no Xcode) XCTest is absent, and Swift Testing fails
# with "plugin for module 'TestingMacros' not found" unless the compiler is told where the plugins live
# (plan section 4.1). With Xcode installed the extra flag is unnecessary and is not passed.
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

swift test ${flags[@]+"${flags[@]}"} "$@"
