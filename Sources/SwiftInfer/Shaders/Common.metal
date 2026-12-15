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

// Rows of the output that one threadgroup of a GEMV computes: one simdgroup per row, four simdgroups per threadgroup of 128 threads.
// The host dispatches ceil(rows / GEMV_ROWS_PER_GROUP) threadgroups (`StepEncoder.gemvRowsPerGroup`).
constant uint GEMV_ROWS_PER_GROUP = 4;

// Batching (M13, plan 7.12). A batch is a list of tokens, and each token is one `BatchItem`: the token id, the KV cache slot of its
// sequence, and the position it takes in that sequence. The CPU writes the list before the step; the kernels read it. The layout
// is four 32-bit words, the same as `BatchItemRecord` in StepEncoder+Batch.swift.
struct BatchItem {
    uint token;
    uint slot;
    uint position;
    uint reserved;
};

// The most vectors one threadgroup of a batched GEMV multiplies per read of a weight row (`StepEncoder.gemvBatchMax`). A batch of
// more vectors is covered by more threadgroups in the second grid dimension, each reading the weights again.
constant uint GEMV_BATCH_MAX = 8;

// How many vectors a threadgroup of `gemv_*_batch` does take: a function constant, index 0, that the host sets to 1, 2, 4 or 8 when
// it builds the pipeline (`MetalContext.pipeline(_:constant:)`), and that is a number to the compiler, not a variable. That is what
// lets the compiler keep the accumulators in registers and drop every test of "is this vector in the tile"; see BatchGemv.metal. A
// kernel built without it (the validation twins) takes GEMV_BATCH_MAX vectors, which is right for any batch.
constant uint GEMV_TILE_VALUE [[function_constant(0)]];
constant uint GEMV_TILE = is_function_constant_defined(GEMV_TILE_VALUE) ? GEMV_TILE_VALUE : GEMV_BATCH_MAX;
