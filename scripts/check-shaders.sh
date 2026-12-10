#!/usr/bin/env bash
# Shader lint (plan 7.8 "Shader lint", verification layer 4c): compiles the Metal source offline with every warning an error.
#
# The product path compiles the shaders at run time with `MTLDevice.makeLibrary(source:)` (decision D3), which reports errors but
# is quiet about warnings. This script takes the SAME text the library compiles, from `swiftinfer shader-source` (so the order in
# which the files are joined exists in one place, not also here), and runs it through the offline compiler with the options of
# the product path (Metal 3.2, safe math) plus -Wall -Wextra -Werror, then through the linker.
#
# It needs the Metal Toolchain (part of Xcode, plan 4.1a). Without it the script says so and skips: that is not a pass.
#
# Usage:
#   scripts/check-shaders.sh              lint the bundled shaders
#   scripts/check-shaders.sh --self-test  prove that the lint rejects a shader that has a warning in it
set -euo pipefail
cd "$(dirname "$0")/.."

if ! xcrun --find metal >/dev/null 2>&1 || ! xcrun --find metallib >/dev/null 2>&1; then
    echo "check-shaders: SKIPPED. xcrun finds no 'metal' compiler: the Metal Toolchain comes with Xcode (plan 4.1a), and this is the Command Line Tools setup. Nothing was checked."
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# lint FILE: the offline compile with the product's options and every warning an error, then the link.
lint() {
    local source="$1"
    xcrun metal -std=metal3.2 -fmetal-math-mode=safe -Wall -Wextra -Werror -c "$source" -o "$tmp/out.air"
    xcrun metallib "$tmp/out.air" -o "$tmp/out.metallib"
}

self_test() {
    local good="$tmp/good.metal" bad="$tmp/bad.metal"
    printf '#include <metal_stdlib>\nusing namespace metal;\nkernel void ok(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n    x[i] += 1.0f;\n}\n' > "$good"
    # An unused variable: a warning, and so an error under -Werror. The runtime compiler would have accepted this shader.
    printf '#include <metal_stdlib>\nusing namespace metal;\nkernel void warns(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n    float unused = 2.0f;\n    x[i] += 1.0f;\n}\n' > "$bad"
    lint "$good" >/dev/null 2>&1 || { echo "self-test FAILED: a clean shader was rejected"; exit 1; }
    if lint "$bad" >/dev/null 2>&1; then echo "self-test FAILED: a shader with an unused variable was accepted"; exit 1; fi
    echo "check-shaders self-test: ok (accepts a clean shader, rejects one with a warning)"
}

if [[ "${1:-}" == "--self-test" ]]; then
    self_test
    exit 0
fi

swift run --quiet swiftinfer shader-source > "$tmp/all.metal"
kernels=$(grep -cE '^kernel[[:space:]]+void' "$tmp/all.metal" || true)
lint "$tmp/all.metal"
echo "check-shaders: ok ($kernels kernels, $(wc -l < "$tmp/all.metal" | tr -d ' ') lines compiled offline with -Wall -Wextra -Werror, then linked)"
