# SwiftInfer

An educational LLM inference engine in Swift and Metal. It loads GGUF files, keeps a KV cache and supports Mixture-of-Experts layers. The code is meant to be read: plain loops for the CPU reference, small Metal kernels next to it, and **no third-party dependencies** (Foundation and Metal only).

The plan, the milestone list and the progress tracker are in [`docs/plans/initiative.md`](docs/plans/initiative.md). One short chapter per milestone is in [`docs/guide/`](docs/guide/). The design follows the [Inference School](vendors/inference-school/README.md) course, included as a submodule.

## Requirements

An Apple Silicon Mac with macOS 15 or later and a Swift 6.2 or newer toolchain. The Command Line Tools are enough; Xcode is not needed.

## Build, run, test

```sh
swift build -c release                     # release builds, whenever you care about speed
.build/release/swiftinfer help
.build/release/swiftinfer metal-info       # GPU limits, runtime shader compile, bandwidth, dispatch cost
scripts/test.sh                            # import allow-list check, then the unit tests
```

`scripts/test.sh` rather than `swift test`: without Xcode, Swift Testing needs an extra compiler flag, and the script adds it. It also checks that the sources import only Foundation and Metal and that `Package.swift` declares no dependencies.

Model weights are never committed (`models/` and `*.gguf` are git-ignored).
