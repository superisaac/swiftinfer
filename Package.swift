// swift-tools-version: 6.2
// SwiftInfer: an educational LLM inference engine in Swift and Metal.
// No package dependencies, on purpose (plan section 1, acceptance item 4). scripts/check-imports.sh enforces it.
import PackageDescription

let package = Package(
    name: "swiftinfer",
    platforms: [.macOS(.v15)],
    products: [
        // The executable target is not called "swiftinfer": on a case-insensitive filesystem its
        // Sources folder would collide with the library's `SwiftInfer` folder. The product name is what users run.
        .executable(name: "swiftinfer", targets: ["SwiftInferCLI"]),
    ],
    targets: [
        .target(
            name: "SwiftInfer",
            // .copy keeps the shaders as plain text: SwiftPM never invokes the offline Metal compiler, which a
            // Command Line Tools-only machine does not have. MetalContext compiles them at runtime.
            // The folder holds only .metal files; Swift sources live in sibling folders.
            resources: [.copy("Shaders")],
            // Optimize the library even in a debug build. Unoptimized, one SmolLM2 step takes 2.3 s (every element of every
            // dot product goes through bounds-checked, non-inlined calls) and the real-model tests need minutes; optimized it
            // takes 0.03 s, the same as a release build. Delete this line to step through the kernels in a debugger.
            // `unsafeFlags` is allowed here because nothing depends on the library: the only product is the executable.
            swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]
        ),
        .executableTarget(name: "SwiftInferCLI", dependencies: ["SwiftInfer"]),
        .testTarget(
            name: "SwiftInferTests",
            dependencies: ["SwiftInfer"],
            // Fixtures/ holds the golden vectors. Tests read them by path, as they read the model files, so SwiftPM
            // must not treat the folder as unhandled resources.
            exclude: ["Fixtures"]),
    ]
)
