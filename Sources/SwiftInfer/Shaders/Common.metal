// Shared header. MetalContext concatenates every shader file into one library and puts this one first,
// so the declarations below are visible to all the others.
//
// Conventions of every kernel in this library (plan section 7.8):
//   - Activations are Float32 and so are the accumulators (plan D7). The CPU oracle sums in Double, so a kernel and its oracle
//     agree to rounding, not bit for bit (plan C11).
//   - A weight matrix is bound at the first byte of its tensor, in the format the file stores (plan D2). Row `r` starts at
//     `r * rowBytes`, and that product is computed in 64 bits (`ulong`), because a tensor can lie above 4 GiB (plan R7).
//   - Sizes and positions arrive as `constant uint &` arguments, one per buffer index, in the order the Swift encoder sets them.
#include <metal_stdlib>
using namespace metal;

// Q8_0 (plan C3): 34 bytes hold 32 weights, a half-precision scale `d` and then 32 signed bytes `qs`. Weight j is d * qs[j].
constant uint Q8_0_BLOCK_WEIGHTS = 32;
constant uint Q8_0_BLOCK_BYTES = 34;

// The sum of `value` over every thread of the threadgroup, delivered to every thread. `scratch` holds one float per
// simdgroup. It has barriers in it, so every thread of the threadgroup must call it (never inside a branch that only some take).
inline float threadgroup_sum(float value, threadgroup float *scratch, uint lane, uint simdIndex, uint simdCount) {
    value = simd_sum(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);     // an earlier call may still be reading `scratch`
    if (lane == 0) scratch[simdIndex] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < simdCount; ++s) total += scratch[s];
    return total;
}

// The largest `value` over the threadgroup, delivered to every thread. Same rules as `threadgroup_sum`.
inline float threadgroup_max(float value, threadgroup float *scratch, uint lane, uint simdIndex, uint simdCount) {
    value = simd_max(value);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) scratch[simdIndex] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = scratch[0];
    for (uint s = 1; s < simdCount; ++s) best = max(best, scratch[s]);
    return best;
}
