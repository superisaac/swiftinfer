#!/usr/bin/env bash
# Enforces the dependency policy of the plan (section 1, acceptance item 4; decision D1):
#   * Package.swift declares no package dependencies.
#   * The library imports only Foundation and Metal; Server/ may also import Darwin for BSD sockets (plan 7.11).
#   * The command-line target imports those plus the library itself.
#   * Tests may also import Testing.
#   * Every folder under Sources/ is a known target, so a new target cannot dodge the check.
#
# Usage:
#   scripts/check-imports.sh [--root DIR]   check the tree under DIR (default: the repository root)
#   scripts/check-imports.sh --self-test    prove the checker rejects a deliberate `import Accelerate`
set -euo pipefail

# check_dir DIR MODULE...  Reports every import in DIR that is not one of the listed modules.
check_dir() {
    local dir="$1"; shift
    [[ -d "$dir" ]] || return 0
    local allowed=" $* "
    local status=0 line file rest number text module
    while IFS= read -r line; do
        file=${line%%:*}; rest=${line#*:}; number=${rest%%:*}; text=${rest#*:}
        module=$(printf '%s\n' "$text" | sed -E \
            's/^[[:space:]]*(@testable[[:space:]]+|@_exported[[:space:]]+)?(public[[:space:]]+|internal[[:space:]]+|package[[:space:]]+)?import[[:space:]]+((struct|class|enum|protocol|func|var|let|typealias)[[:space:]]+)?([A-Za-z0-9_]+).*/\5/')
        if [[ "$allowed" != *" $module "* ]]; then
            echo "$file:$number: 'import $module' is not allowed here (allowed:$allowed)"
            status=1
        fi
    done < <(grep -rnE '^[[:space:]]*(@testable[[:space:]]+|@_exported[[:space:]]+)?(public[[:space:]]+|internal[[:space:]]+|package[[:space:]]+)?import[[:space:]]' --include='*.swift' "$dir" || true)
    return $status
}

# check_dir_excluding DIR MODULES... SKIP: like check_dir, but the lines under SKIP are left to their own check.
check_dir_excluding() {
    local dir="$1"; shift
    local skip="${!#}"
    local modules=("${@:1:$#-1}")
    [[ -d "$dir" ]] || return 0
    local status=0 line file rest number text module
    while IFS= read -r line; do
        file=${line%%:*}
        [[ "$file" == "$skip"/* ]] && continue
        rest=${line#*:}; number=${rest%%:*}; text=${rest#*:}
        module=$(printf '%s\n' "$text" | sed -E \
            's/^[[:space:]]*(@testable[[:space:]]+|@_exported[[:space:]]+)?(public[[:space:]]+|internal[[:space:]]+|package[[:space:]]+)?import[[:space:]]+((struct|class|enum|protocol|func|var|let|typealias)[[:space:]]+)?([A-Za-z0-9_]+).*/\5/')
        local allowed=" ${modules[*]} "
        if [[ "$allowed" != *" $module "* ]]; then
            echo "$file:$number: 'import $module' is not allowed here (allowed:$allowed)"
            status=1
        fi
    done < <(grep -rnE '^[[:space:]]*(@testable[[:space:]]+|@_exported[[:space:]]+)?(public[[:space:]]+|internal[[:space:]]+|package[[:space:]]+)?import[[:space:]]' --include='*.swift' "$dir" || true)
    return $status
}

check_tree() {
    local root="$1" status=0 target
    if grep -nE '\.package\(' "$root/Package.swift" >/dev/null 2>&1; then
        echo "$root/Package.swift: declares a package dependency; this project has none"
        status=1
    fi
    if [[ -d "$root/Sources" ]]; then
        for target in "$root"/Sources/*/; do
            case "$(basename "$target")" in
                SwiftInfer|SwiftInferCLI) ;;
                *) echo "$target: unknown target folder; add it to scripts/check-imports.sh on purpose"; status=1 ;;
            esac
        done
    fi
    check_dir_excluding "$root/Sources/SwiftInfer" Foundation Metal "$root/Sources/SwiftInfer/Server" || status=1
    check_dir "$root/Sources/SwiftInfer/Server" Foundation Metal Darwin || status=1
    check_dir "$root/Sources/SwiftInferCLI" Foundation Metal SwiftInfer || status=1
    check_dir "$root/Tests" Foundation Metal Testing SwiftInfer || status=1
    return $status
}

self_test() {
    local self tmp
    self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
    tmp=$(mktemp -d)
    trap "rm -rf '$tmp'" EXIT   # expanded now: $tmp is local and would be gone when the trap fires
    mkdir -p "$tmp/Sources/SwiftInfer" "$tmp/Sources/SwiftInferCLI" "$tmp/Tests/SwiftInferTests"
    printf '// swift-tools-version: 6.2\nimport PackageDescription\nlet package = Package(name: "x", targets: [])\n' > "$tmp/Package.swift"
    printf 'import Foundation\nimport Metal\n' > "$tmp/Sources/SwiftInfer/Good.swift"
    printf 'import Foundation\nimport SwiftInfer\n' > "$tmp/Sources/SwiftInferCLI/main.swift"
    printf 'import Testing\n@testable import SwiftInfer\n' > "$tmp/Tests/SwiftInferTests/T.swift"

    "$self" --root "$tmp" >/dev/null || { echo "self-test FAILED: a clean tree was rejected"; exit 1; }

    printf 'import Accelerate\n' > "$tmp/Sources/SwiftInfer/Bad.swift"
    if "$self" --root "$tmp" >/dev/null 2>&1; then echo "self-test FAILED: 'import Accelerate' was not rejected"; exit 1; fi
    printf '@testable import struct Accelerate.vDSP\n' > "$tmp/Sources/SwiftInfer/Bad.swift"
    if "$self" --root "$tmp" >/dev/null 2>&1; then echo "self-test FAILED: a qualified Accelerate import was not rejected"; exit 1; fi
    rm "$tmp/Sources/SwiftInfer/Bad.swift"

    mkdir "$tmp/Sources/Extra"
    if "$self" --root "$tmp" >/dev/null 2>&1; then echo "self-test FAILED: an unknown target folder was not rejected"; exit 1; fi
    rmdir "$tmp/Sources/Extra"

    printf '// swift-tools-version: 6.2\nimport PackageDescription\nlet package = Package(name: "x",\n    dependencies: [.package(url: "https://example.com/x", from: "1.0.0")], targets: [])\n' > "$tmp/Package.swift"
    if "$self" --root "$tmp" >/dev/null 2>&1; then echo "self-test FAILED: a package dependency was not rejected"; exit 1; fi

    echo "check-imports self-test: ok (rejects Accelerate, a qualified import, an unknown target and a package dependency)"
}

case "${1:-}" in
    --self-test) self_test ;;
    --root)      check_tree "${2:?--root needs a directory}" && echo "imports ok: $2" ;;
    "")          root="$(cd "$(dirname "$0")/.." && pwd)"; check_tree "$root" && echo "imports ok: Foundation and Metal (and Darwin in Server/ only), no package dependencies" ;;
    *)           echo "usage: $0 [--root DIR | --self-test]" >&2; exit 2 ;;
esac
