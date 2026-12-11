#!/usr/bin/env bash
# Runs the import checks, then the unit tests. Extra arguments go to `swift test` (for example --filter GGUF).
#
#   scripts/test.sh                    the whole suite
#   scripts/test.sh --validate         the Metal tests again under Metal API and shader validation, then the validation gate
#
# Why a wrapper: on a Mac with only the Command Line Tools (no Xcode) XCTest is absent, and Swift Testing fails
# with "plugin for module 'TestingMacros' not found" unless the compiler is told where the plugins live
# (plan section 4.1). With Xcode installed the extra flag is unnecessary and is not passed.
#
# Traps this script closes:
#   - `--filter` matches Swift type and function names, not the display names shown in the output. A filter that
#     matches nothing makes `swift test` print a warning and exit 0, which looks like a pass. Here it is a failure.
#   - Tests that need a real model are skipped when the file is absent. The skip is printed by Swift Testing; this
#     script repeats the count at the end so that a run with everything skipped is not mistaken for a full run.
#   - Metal's validation reports an out-of-bounds access in a kernel only as a line of output: the command buffer still
#     completes without an error, and `swift test` still exits 0 (plan 4.1a). With --validate the log is therefore scanned by
#     scripts/check-validation-log.sh, which fails on a report about a real kernel and also on a deliberate out-of-bounds twin
#     that validation did not report (a gate that cannot fire proves nothing).
#
# --validate runs the tests whose names contain "Metal" unless you give a --filter of your own. Shader validation makes the
# kernels slower; the filter keeps the CPU-only suites out of it.
set -euo pipefail
cd "$(dirname "$0")/.."

validate=0
arguments=()
for argument in "$@"; do
    if [[ "$argument" == "--validate" ]]; then validate=1; else arguments+=("$argument"); fi
done

scripts/check-imports.sh --self-test
scripts/check-imports.sh

flags=()
clt=/Library/Developer/CommandLineTools
plugins="$clt/usr/lib/swift/host/plugins/testing"
if [[ "$(xcode-select -p 2>/dev/null || true)" == "$clt" && -d "$plugins" ]]; then
    flags=(-Xswiftc -plugin-path -Xswiftc "$plugins")
fi

min_twins=0
if (( validate )); then
    scripts/check-validation-log.sh --self-test
    # The three variables of plan 4.1a. The first two turn validation on. Without the third the report is redacted to <private>.
    export MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 OS_ACTIVITY_DT_MODE=YES
    given_filter=0
    for argument in ${arguments[@]+"${arguments[@]}"}; do
        if [[ "$argument" == "--filter" || "$argument" == --filter=* ]]; then given_filter=1; fi
    done
    if (( given_filter == 0 )); then
        arguments+=(--filter Metal)
        # With the default filter the twin tests run, and every one of them must have been reported. The floor is the number of
        # twin kernels today; it is raised when a kernel family is added.
        min_twins=14
    fi
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
status=0
swift test ${flags[@]+"${flags[@]}"} ${arguments[@]+"${arguments[@]}"} 2>&1 | tee "$log" || status=$?

if grep -q "No matching test cases were run" "$log"; then
    echo "error: the filter matched no tests. --filter takes part of a Swift type or function name (try GGUF or MetalContext)." >&2
    exit 1
fi
skipped="$(grep -c "skipped" "$log" || true)"
if [[ "$skipped" -gt 0 ]]; then
    echo "note: $skipped skip message(s) above. Tests that need model files are skipped until scripts/fetch-models.sh has fetched them." >&2
fi

if (( validate )); then
    if ! scripts/check-validation-log.sh "$log" --min-twins "$min_twins"; then
        status=1
    fi
    if (( min_twins == 0 )); then
        echo "note: a --filter was given, so the twin tests were not required to run; this run does not prove that the gate can fire." >&2
    fi
fi
exit "$status"
