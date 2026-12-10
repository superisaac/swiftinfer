#!/usr/bin/env bash
# Downloads the pinned model files that the tests and the later milestones use, and verifies every byte.
#
#   scripts/fetch-models.sh list                  what is pinned and what is already on disk
#   scripts/fetch-models.sh get NAME...           download the whole file, verify size and SHA-256
#   scripts/fetch-models.sh headers NAME...       download only the first 2 MiB and make a sparse file of the true size
#
# The two OLMoE files are 7.4 GB and 3.9 GB. M1 needs only their headers (the tensor directory ends before byte
# 1,785,952), so `headers` fetches 2 MiB each and the rest of the sparse file stays zero. Tests that need real weights
# (M7 onward) use `get`. The reader never touches the missing bytes, which is exactly what the known-answer tests check:
# `dataStart + the last tensor's end == the file size`.
#
# Where files go: $SWIFTINFER_MODELS, or ./models next to this repository's Package.swift (git-ignored).
#   models/<file>.gguf          a full, verified download
#   models/headers/<file>.gguf  a header-only sparse copy; it is not a usable model
#
# Pinned values are plan Appendix A. A repository can be re-uploaded, so URLs name an immutable revision and every
# download is checked against the size and SHA-256 recorded when the plan was written.
set -euo pipefail
cd "$(dirname "$0")/.."

models_dir="${SWIFTINFER_MODELS:-$PWD/models}"
header_bytes=2097152

# name|repo|revision|file|bytes|sha256|sha256 of the first 2 MiB (empty: headers mode not offered)
spec() {
    case "$1" in
        smollm2-135m-q8)
            echo "bartowski/SmolLM2-135M-Instruct-GGUF|09816acd5d99df7be770d85ea30822623dab342c|SmolLM2-135M-Instruct-Q8_0.gguf|144811360|5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83|" ;;
        olmoe-q8)
            echo "allenai/OLMoE-1B-7B-0924-Instruct-GGUF|02ab6ea6894a8418eb14f6d8ee1bfb08bd298080|olmoe-1b-7b-0924-instruct-q8_0.gguf|7359943136|d089e8b12dee00764c1783f6c557a2ddd1f680ffb0d22b44ad28ef25f8909c66|f90404c57bfda9b3f1c504e984c2de235fad5bdd6a84f088746642d6ae309384" ;;
        olmoe-q4)
            echo "allenai/OLMoE-1B-7B-0924-Instruct-GGUF|02ab6ea6894a8418eb14f6d8ee1bfb08bd298080|olmoe-1b-7b-0924-instruct-q4_0.gguf|3928037856|361e8d83f0820e50d0ed1a13b10586ed9f476d99dcaf6aafd14f07e11840b22b|e3390431bc1ca6cdd42af75d9c6bb63d401bf0c384fc9fe5ee187faa11f608a4" ;;
        *) return 1 ;;
    esac
}
names="smollm2-135m-q8 olmoe-q8 olmoe-q4"

die() { echo "error: $*" >&2; exit 1; }

sha256_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
size_of() { stat -f %z "$1"; }

# curl with https only, also after redirects, and a few retries. The caller adds -o and the URL.
# HTTP/1.1 and a low-speed abort: the Hugging Face CDN closed HTTP/2 streams repeatedly during M7 (curl error 18, "transfer
# closed"), and a stalled stream otherwise waits forever. With --continue-at - the next attempt resumes where this one stopped.
fetch() {
    curl --http1.1 --fail --location --proto '=https' --proto-redir '=https' --retry 3 --retry-delay 2 --show-error \
        --speed-limit 100000 --speed-time 30 "$@"
}

fields() {   # sets name-independent variables from the spec of $1
    local line
    line="$(spec "$1")" || die "unknown model '$1'. Known: $names"
    IFS='|' read -r repo revision file bytes sha prefix_sha <<<"$line"
    url="https://huggingface.co/$repo/resolve/$revision/$file"
}

cmd_list() {
    printf '%-18s %14s  %s\n' NAME BYTES STATE
    for name in $names; do
        fields "$name"
        state="missing"
        if [[ -f "$models_dir/$file" && "$(size_of "$models_dir/$file")" == "$bytes" ]]; then
            state="present (size matches; run 'get $name' to verify the hash)"
        elif [[ -f "$models_dir/headers/$file" ]]; then
            state="header-only sparse copy"
        fi
        printf '%-18s %14s  %s\n' "$name" "$bytes" "$state"
    done
    echo "directory: $models_dir"
}

cmd_get() {
    fields "$1"
    mkdir -p "$models_dir"
    local final="$models_dir/$file" part="$models_dir/$file.part"
    if [[ -f "$final" && "$(size_of "$final")" == "$bytes" && "$(sha256_of "$final")" == "$sha" ]]; then
        echo "$1: already downloaded and verified ($final)"
        return
    fi
    echo "$1: downloading $bytes bytes from $url"
    # A progress bar only when a person is watching; in a log it would be thousands of lines.
    local progress=--silent
    [[ -t 2 ]] && progress=--progress-bar
    fetch --continue-at - $progress --output "$part" "$url"
    [[ "$(size_of "$part")" == "$bytes" ]] || die "$1: downloaded $(size_of "$part") bytes, expected $bytes (the partial file stays at $part; run again to resume)"
    [[ "$(sha256_of "$part")" == "$sha" ]] || die "$1: SHA-256 mismatch. Delete $part and try again; if it repeats, the upstream file changed and plan Appendix A needs review"
    mv "$part" "$final"
    echo "$1: verified ($final)"
}

cmd_headers() {
    fields "$1"
    [[ -n "$prefix_sha" ]] || die "$1 is small; use 'get $1'"
    mkdir -p "$models_dir/headers"
    local final="$models_dir/headers/$file" scratch
    if [[ -f "$final" && "$(size_of "$final")" == "$bytes" ]] \
        && [[ "$(head -c "$header_bytes" "$final" | shasum -a 256 | cut -d' ' -f1)" == "$prefix_sha" ]]; then
        echo "$1: header-only copy already present and verified ($final)"
        return
    fi
    scratch="$(mktemp "$models_dir/headers/.fetch.XXXXXX")"
    trap "rm -f '$scratch'" RETURN
    echo "$1: fetching the first $header_bytes bytes of $url"
    fetch --silent --range "0-$((header_bytes - 1))" --output "$scratch" "$url"
    [[ "$(size_of "$scratch")" == "$header_bytes" ]] || die "$1: the server returned $(size_of "$scratch") bytes for a $header_bytes-byte range"
    [[ "$(sha256_of "$scratch")" == "$prefix_sha" ]] || die "$1: SHA-256 of the first $header_bytes bytes does not match the pinned value (computed $(sha256_of "$scratch"))"
    cp "$scratch" "$final"
    truncate -s "$bytes" "$final"          # a sparse file: the bytes after the prefix read as zeros and use no disk
    echo "$1: wrote $final ($bytes bytes, $(( $(stat -f %b "$final") * 512 / 1024 )) KiB on disk)"
}

case "${1:-}" in
    list) cmd_list ;;
    get|headers)
        mode="$1"; shift
        [[ $# -gt 0 ]] || die "usage: $0 $mode NAME...   (names: $names)"
        for name in "$@"; do "cmd_$mode" "$name"; done ;;
    *)
        sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
        echo "names: $names"
        [[ -z "${1:-}" || "$1" == "help" || "$1" == "--help" ]] || exit 1 ;;
esac
