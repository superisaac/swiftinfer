#!/usr/bin/env bash
# Reads the output of a test run under Metal's API and shader validation and decides whether the validation gate passes
# (plan 7.8 "Validation gate", verification layer 4b; plan 4.1a for how validation reports).
#
# Validation reports an out-of-bounds access through its output only: the command buffer still completes with no error. So the
# gate is a scan of the log, and it rests on three rules:
#   1. Validation was really on: both banners are in the log, and no report is redacted to <private>.
#   2. A real kernel produced no report. Every `[GPUDebug]` line must name a kernel whose function starts with `twin_`
#      (the deliberate out-of-bounds twins of MetalValidationTwinTests), and nothing else may abort the run.
#   3. The gate can fire. Each twin announces itself with a line `twin kernel: twin_<name>` before it goes out of bounds, and the
#      log must hold a `[GPUDebug]` report for that function. A twin without a report means the gate would not have caught
#      the same bug in a real kernel.
#
# Usage:
#   scripts/check-validation-log.sh LOG [--min-twins N]   judge a log (exit 0: pass, 1: fail)
#   scripts/check-validation-log.sh --self-test           prove the scan on made-up logs, each broken in one way
set -euo pipefail

judge() {
    local log="$1" min_twins="$2" status=0
    local banner
    for banner in "Metal API Validation Enabled" "Metal GPU Validation Enabled"; do
        if ! grep -qF "$banner" "$log"; then
            echo "gate FAILED: the log has no '$banner' line, so validation was not on"
            status=1
        fi
    done

    local reports
    reports=$(grep -F '[GPUDebug]' "$log" || true)
    if grep -qF '<private>' <<<"$reports"; then
        echo "gate FAILED: a report is redacted to <private>; run with OS_ACTIVITY_DT_MODE=YES to see it"
        status=1
    fi

    # The kernel function each report names; a report that names none is a failure too.
    local named=() report kernel
    while IFS= read -r report; do
        [[ -z "$report" ]] && continue
        kernel=$(sed -n 's/.*executing kernel function: "\([^"]*\)".*/\1/p' <<<"$report")
        if [[ -z "$kernel" ]]; then
            echo "gate FAILED: a report names no kernel function: $report"
            status=1
        elif [[ "$kernel" != twin_* ]]; then
            echo "gate FAILED: validation reports a REAL kernel, '$kernel': $report"
            status=1
        else
            named+=("$kernel")
        fi
    done <<<"$reports"

    if grep -qE "failed assertion|exited with unexpected signal" "$log"; then
        echo "gate FAILED: the run was aborted:"
        grep -E "failed assertion|exited with unexpected signal" "$log" | head -3 | cut -c1-300
        status=1
    fi

    local announced=() line
    while IFS= read -r line; do
        [[ -n "$line" ]] && announced+=("${line#twin kernel: }")
    done < <(grep -E '^twin kernel: twin_[A-Za-z0-9_]+$' "$log" || true)

    local twin
    for twin in ${announced[@]+"${announced[@]}"}; do
        if ! printf '%s\n' ${named[@]+"${named[@]}"} | grep -qx "$twin"; then
            echo "gate FAILED: $twin went out of bounds on purpose and validation did not report it"
            status=1
        fi
    done
    if (( ${#announced[@]} < min_twins )); then
        echo "gate FAILED: ${#announced[@]} twin(s) announced themselves, at least $min_twins expected: did the twin tests run?"
        status=1
    fi

    if (( status == 0 )); then
        echo "validation gate: ok. ${#named[@]} report(s), all of them from the ${#announced[@]} twin kernels; none from a real kernel"
    fi
    return $status
}

self_test() {
    local self tmp
    self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
    tmp=$(mktemp -d)
    trap "rm -rf '$tmp'" EXIT
    local banners=$'2026-12-10 16:15:41.826682+0800 swiftpm-testing-helper[54880:4424864] Metal API Validation Enabled\n2026-12-10 16:15:41.826891+0800 swiftpm-testing-helper[54880:4424864] Metal GPU Validation Enabled'
    # A report as validation prints it (measured on this machine): a header line, then the buffer, the pipeline and the source frame.
    report() {
        printf '2026-12-10 16:15:42.030021+0800 swiftpm-testing-helper[54880:4424875] [GPUDebug] Invalid device store at offset 18432, executing kernel function: "%s" \nbuffer: <unnamed>, length:18432, resident:Read Write\npipeline: "(null)", UID: "ABC" encoder: "0", dispatch: 0\n\t* frame #0: %s() - /Twins.metal:49:12\n' "$1" "$1"
    }
    expect() {   # expect pass|fail LOGFILE [options] -- what it proves
        local want="$1" file="$2"; shift 2
        local out got=pass
        out=$("$self" "$file" "$@" 2>&1) || got=fail
        if [[ "$got" != "$want" ]]; then
            echo "self-test FAILED: expected the gate to $want, and it did not: $*"
            echo "$out"
            exit 1
        fi
    }

    { echo "$banners"; echo "twin kernel: twin_a"; report twin_a; echo "twin kernel: twin_b"; report twin_b; report twin_b; } > "$tmp/clean.log"
    expect pass "$tmp/clean.log"
    expect pass "$tmp/clean.log" --min-twins 2

    { echo "$banners"; echo "twin kernel: twin_a"; report twin_a; report gemv_q8_0; } > "$tmp/real.log"
    expect fail "$tmp/real.log"

    { echo "$banners"; echo "twin kernel: twin_a"; echo "twin kernel: twin_b"; report twin_a; } > "$tmp/unreported.log"
    expect fail "$tmp/unreported.log"

    expect fail "$tmp/clean.log" --min-twins 3

    { echo "twin kernel: twin_a"; report twin_a; } > "$tmp/nobanner.log"
    expect fail "$tmp/nobanner.log"

    { echo "$banners"; echo "twin kernel: twin_a"; report twin_a; printf '[GPUDebug] <private>\n'; } > "$tmp/redacted.log"
    expect fail "$tmp/redacted.log"

    { echo "$banners"; echo "twin kernel: twin_a"; report twin_a; printf '2026 x [GPUDebug] something else entirely\n'; } > "$tmp/unknown.log"
    expect fail "$tmp/unknown.log"

    { echo "$banners"; echo "twin kernel: twin_a"; report twin_a; echo "validateComputeFunctionArguments:1267: failed assertion \`Functon(attention_decode): total used threadgroupMemoryLength(33024) must be <= 32768.'"; } > "$tmp/aborted.log"
    expect fail "$tmp/aborted.log"

    { echo "$banners"; echo "ordinary test output"; } > "$tmp/quiet.log"
    expect pass "$tmp/quiet.log"
    expect fail "$tmp/quiet.log" --min-twins 1

    echo "check-validation-log self-test: ok (passes a clean log; fails a real-kernel report, an unreported twin, too few twins, missing banners, a redacted or unrecognized report and an aborted run)"
}

case "${1:-}" in
    --self-test) self_test ;;
    "")          echo "usage: $0 LOG [--min-twins N] | --self-test" >&2; exit 2 ;;
    *)
        log="$1"; min_twins=0
        if [[ "${2:-}" == "--min-twins" ]]; then min_twins="${3:?--min-twins needs a number}"; fi
        [[ -f "$log" ]] || { echo "no such log: $log" >&2; exit 2; }
        judge "$log" "$min_twins"
        ;;
esac
