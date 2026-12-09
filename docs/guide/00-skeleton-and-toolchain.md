# 00 · Skeleton and toolchain

Milestone M0 contains nothing about language models yet. It proves that this Mac can compile Swift, compile Metal shaders at runtime, run them, and measure itself. Every later claim about speed starts from the two numbers measured here.

**Course lessons:** P000 (setup), P001 (the first kernel), P006 (roofline measurement).

## What exists after M0

| Path | What it is |
| --- | --- |
| `Package.swift` | Swift tools 6.2, macOS 15, **no dependencies**. A library `SwiftInfer`, an executable target `SwiftInferCLI` whose product is named `swiftinfer`, and a test target. |
| `Sources/SwiftInfer/Shaders/` | `.metal` files, shipped as plain-text resources. `Common.metal` is the shared header; `Probe.metal` holds three tiny kernels. |
| `Sources/SwiftInfer/Metal/` | `MetalContext` (device, queue, runtime-compiled library, pipeline cache), `MetalProbe` (the measurements), `MetalInfo` (the report), `BufferViews` (the only typed views of GPU memory). |
| `Sources/SwiftInferCLI/` | The command line. Arguments are parsed by hand. |
| `scripts/test.sh` | Import check, then `swift test` with the extra flag a Command Line Tools-only Mac needs. |
| `scripts/check-imports.sh` | Fails if `Sources/` imports anything but Foundation and Metal, or if `Package.swift` has a dependency. It tests itself with `--self-test`. |

## Try it

```sh
swift build -c release
.build/release/swiftinfer metal-info
scripts/test.sh
```

## Why runtime compilation

The course compiles shaders offline with `xcrun metal`. A Mac with only the Command Line Tools has no offline compiler. So the shader files are copied into the build as resources (`.copy("Shaders")`, which makes SwiftPM leave them alone) and `MetalContext` hands their text to `device.makeLibrary(source:)` when the program starts. A side effect is that a shader is just a string, which is easy to read and to test.

`MetalContext` joins the files with `Common.metal` first and puts a `#line 1 "File.metal"` before each, so a compiler error names the real file and line. A unit test checks that.

## What the two numbers mean

`metal-info` measures **memory bandwidth** and **dispatch cost**, because a decoder is limited by them (plan section 10):

- A token's decode step reads almost every weight once, so the best possible speed is `bandwidth ÷ bytes read per token`. Measured here: about 350 GB/s.
- A step is also made of about 400 small kernels. If each dispatch costs a couple of microseconds, that is a floor under the token time, whatever the bandwidth. Measured here: about 1 to 2 microseconds per dependent dispatch.

Both kernels check their own work. The bandwidth kernel XORs everything it reads, and the CPU XORs the same buffer; a kernel that skipped memory would be fast and wrong, and the report says `matches CPU: yes`. The dispatch kernel adds one to a counter, so a final value of 1,000 proves each dispatch saw the previous one's write.

## Surprises worth knowing

- **XCTest is not installed**, and Swift Testing fails with `plugin for module 'TestingMacros' not found` unless the compiler is given the plugin directory. `scripts/test.sh` adds it only when it is needed.
- **`swift build` prints three linker warnings** about search paths under `/Library/Developer/CommandLineTools/Developer`. They come from the toolchain layout, not from this code, and are harmless.
- **Compile time has three regimes.** The first compile in a fresh process took 443 ms (it starts Metal's compiler service). The same shaders again took 1 ms, because Metal caches libraries by source text. Changed text with the service already running took about 43 ms. A real model will have more kernels, so M5 measures the total again (plan risk R6).
- **Dispatch cost varies between runs**, from about 1.1 to 2.3 microseconds on the GPU clock. The plan's earlier throwaway probe saw 1.1. Treat it as "a couple of microseconds".
- **A test caught a weak test.** The first bandwidth pattern XORed to zero over the whole buffer, so a kernel that read nothing would have matched. The fill now returns its XOR and guarantees it is non-zero.

## Read the code in this order

1. `Shaders/Probe.metal`: three kernels, each a few lines.
2. `Metal/MetalContext.swift`: how Swift finds, compiles and runs them.
3. `Metal/MetalProbe.swift`: the measurements and their checks.
4. `Tests/SwiftInferTests/MetalContextTests.swift`: what is promised.
