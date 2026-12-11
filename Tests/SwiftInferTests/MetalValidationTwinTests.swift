// M5 tests, part 7: the deliberate out-of-bounds twins of every kernel family (verification layer 4b; plan 7.8 "Validation gate").
//
// `scripts/test.sh --validate` runs the Metal tests under Metal API and shader validation and fails if the output has a
// `[GPUDebug]` line for a real kernel. That gate is only worth something if it is shown to fire, and validation reports a violation
// through its output alone (the command buffer completes without an error, plan 4.1a). These tests make the proof:
//
//   - the twin text is the real kernel's, under another name, with its bounds guard cut out (or, for a kernel with no guard,
//     launched with a forged size), and the cut is the only difference;
//   - in bounds, a twin gives the real kernel's result bit for bit, and the real kernel gives what the CPU works out;
//   - past its bounds, a twin runs to completion, and (outside validation) its stores can be seen in the slack after the buffer;
//     it announces itself on standard error as `twin kernel: twin_<name>` just before, and the gate requires a `[GPUDebug]` report
//     naming that function for every announcement.
//
// Without validation these tests prove that the overshoot really happens. With it they produce the reports that the gate counts.

import Foundation
import Metal
import Testing
@testable import SwiftInfer

@Suite("M5 · Metal validation twins: the gate can fire")
struct MetalValidationTwinTests {
    private static let cut = "/* the bounds guard is deliberately missing from this twin */"

    /// The bundled shader text and the twin of `item`, compiled together under the options of the product path.
    private static func context(for item: TwinCase) throws -> MetalContext {
        let source = try MetalContext.bundledShaderSource()
        // The `#line` makes a validation report point into "Twins.metal" and not into the last bundled file.
        return try MetalContext(source: source + "\n#line 1 \"Twins.metal\"\n" + (try Twin.make(item.kernel, removingGuard: item.removesGuard, in: source)))
    }

    @Test("the twin is the real kernel's text under another name, minus its guard, and nothing else", arguments: TwinCases.all)
    func twinText(_ item: TwinCase) throws {
        let source = try MetalContext.bundledShaderSource()
        let real = try Twin.text(of: item.kernel, in: source)
        let twin = try Twin.make(item.kernel, removingGuard: item.removesGuard, in: source)
        let statement = Twin.guardStatement(in: real)
        // A kernel whose guard is not a bounds check (the router's "only thread 0 works") is twinned by forging an argument,
        // and the guard stays; every other kernel with a guard has it cut out.
        if item.removesGuard {
            #expect(statement != nil, "\(item.kernel): the case says there is a guard to cut, but none was found")
        } else {
            #expect(statement == nil || item.kernel == "moe_router_topk",
                    "\(item.kernel): a guard stays only where it is not a bounds check")
        }
        #expect(twin != real && twin.contains("kernel void twin_\(item.kernel)(") && !twin.contains("kernel void \(item.kernel)("))
        if let statement, item.removesGuard {
            #expect(!twin.contains(statement) && twin.contains(Self.cut), "the guard '\(statement)' must be gone")
        }
        // Undo the two edits and the real text is back: nothing else was touched.
        var undone = twin.replacingOccurrences(of: "twin_\(item.kernel)(", with: "\(item.kernel)(")
        if let statement, item.removesGuard { undone = undone.replacingOccurrences(of: Self.cut, with: statement) }
        #expect(undone == real)
    }

    @Test("a twin that is not told to cut anything is the same text under another name, and a guard that occurs twice is refused")
    func surgeryEdges() throws {
        let source = try MetalContext.bundledShaderSource()
        let renamed = try Twin.make("rmsnorm", removingGuard: true, in: source)
        #expect(renamed == (try Twin.text(of: "rmsnorm", in: source)).replacingOccurrences(of: "void rmsnorm(", with: "void twin_rmsnorm("))
        #expect(throws: TwinError.self) { try Twin.text(of: "no_such_kernel", in: source) }
        let doubled = "kernel void k(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n    if (i >= 4) return;\n    if (i >= 4) return;\n}\n"
        #expect(throws: TwinError.self) { try Twin.make("k", removingGuard: true, in: doubled) }
        #expect(throws: TwinError.self) { try Twin.text(of: "k", in: "kernel void k(int a) { if (a) {") }
        #expect(Twin.kernelNames(in: doubled) == ["k"])
    }

    @Test("every kernel of the library has a twin, or is a sibling with the same guard as the twinned kernel it stands behind")
    func coverage() throws {
        let source = try MetalContext.bundledShaderSource()
        let declared = Twin.kernelNames(in: source)
        #expect(Set(declared).count == declared.count, "a kernel name is declared twice")
        let library = Set(declared).subtracting(Twin.probes)
        let twinned = Set(TwinCases.all.map(\.kernel))
        #expect(twinned.count == TwinCases.all.count, "two cases for one kernel")
        #expect(library == twinned.union(TwinCases.siblings.keys), "kernels without a twin or a sibling: \(library.subtracting(twinned).subtracting(TwinCases.siblings.keys).sorted())")
        #expect(twinned.isDisjoint(with: TwinCases.siblings.keys) && Twin.probes.isSubset(of: Set(declared)))
        for (sibling, representative) in TwinCases.siblings {
            let statement = try Twin.guardStatement(of: sibling, in: source)
            #expect(twinned.contains(representative) && statement != nil, "\(sibling)")
            #expect(statement == (try Twin.guardStatement(of: representative, in: source)), "\(sibling) must have \(representative)'s guard")
        }
        #expect(Set(try MetalContext().library.functionNames) == Set(declared), "the compiled library and the source agree on the kernels")
    }

    @Test("in bounds a twin gives the real kernel's result bit for bit, and the real kernel gives what the CPU works out", arguments: TwinCases.all)
    func inBounds(_ item: TwinCase) throws {
        let context = try Self.context(for: item)
        let real = try item.run(TwinLaunch(context: context, pipeline: try context.pipeline(item.kernel), outOfBounds: false))
        let copy = try item.run(TwinLaunch(context: context, pipeline: try context.pipeline(Twin.prefix + item.kernel), outOfBounds: false))
        #expect(!real.isEmpty && real.allSatisfy { $0.isFinite }, "\(item.kernel)")
        #expect(real.map(\.bitPattern) == copy.map(\.bitPattern), "\(item.kernel): the twin differs from the kernel before it goes out of bounds")
        if let expected = item.expected {
            let difference = CaptureDifference(
                name: item.kernel, reference: expected(), candidate: real, tolerance: CaptureTolerance(absolute: 1e-5, relative: 1e-5))
            #expect(difference.withinTolerance && difference.largestMagnitude > 0,
                    "\(item.kernel): \(difference.worstRatio) of the allowance at element \(difference.worstIndex)")
        }
    }

    @Test("past its bounds a twin completes; its stores land after the end of the buffer; under validation it is reported by name",
          arguments: TwinCases.all)
    func pastTheEnd(_ item: TwinCase) throws {
        let context = try Self.context(for: item)
        let launch = TwinLaunch(context: context, pipeline: try context.pipeline(Twin.prefix + item.kernel), outOfBounds: true)
        // Written to standard error, which is not buffered, so that the gate can pair it with the report whatever the order.
        FileHandle.standardError.write(Data("twin kernel: \(Twin.prefix)\(item.kernel)\n".utf8))
        _ = try item.run(launch)
        #expect(launch.watched.isEmpty == !item.stores, "\(item.kernel): stores \(item.stores), watched buffers \(launch.watched.map(\.name))")
        // Validation may stop the store it reports, so the slack is looked at only when it is off.
        if !isShaderValidationActive {
            for (name, buffer, bytes) in launch.watched {
                #expect(TwinLaunch.slackChanged(buffer, bytes: bytes),
                        "\(item.kernel): nothing was stored after the end of '\(name)', so the launch did not go out of bounds")
            }
        }
    }

    @Test("the real kernel, launched past its bounds exactly as its twin is, stores nothing after the end of a buffer: its guard holds",
          arguments: TwinCases.all.filter(\.removesGuard))
    func realGuardsHold(_ item: TwinCase) throws {
        let context = try MetalContext()
        let pipeline = try context.pipeline(item.kernel)
        let outside = TwinLaunch(context: context, pipeline: pipeline, outOfBounds: true)
        let result = try item.run(outside)
        #expect(outside.watched.isEmpty == !item.stores)
        for (name, buffer, bytes) in outside.watched {
            #expect(!TwinLaunch.slackChanged(buffer, bytes: bytes),
                    "\(item.kernel): a thread past the end stored after the end of '\(name)', so the guard is wrong by at least one element")
        }
        // The elements inside the buffers are what the launch with the right number of threads gives, bit for bit.
        let inside = try item.run(TwinLaunch(context: context, pipeline: pipeline, outOfBounds: false))
        #expect(result.map(\.bitPattern) == inside.map(\.bitPattern), "\(item.kernel): the extra threads changed the result")
    }

    @Test("a launch refuses to go out of bounds from a buffer without slack, instead of damaging a neighbor")
    func slackIsChecked() throws {
        let context = try MetalContext()
        let launch = TwinLaunch(context: context, pipeline: try context.pipeline("add_one"), outOfBounds: true)
        // 64 bytes: Metal packs a buffer this small among others (measured: allocatedSize equals the length).
        #expect(throws: TwinError.self) { try launch.floats([Float](repeating: 0, count: 16), name: "small", overshoot: 64, watch: true) }
        let big = try launch.floats([Float](repeating: 0, count: TwinCases.size), name: "big", overshoot: 256, watch: true)
        #expect(big.allocatedSize - big.length >= 256 && !TwinLaunch.slackChanged(big, bytes: 256))
        // In bounds nothing is demanded or watched.
        let inside = TwinLaunch(context: context, pipeline: try context.pipeline("add_one"), outOfBounds: false)
        _ = try inside.floats([0], name: "tiny", overshoot: 64, watch: true)
        #expect(inside.watched.isEmpty)
    }
}
