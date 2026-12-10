// RMSNorm (course P010; plan convention C12): out[i] = x[i] / sqrt(mean(x^2) + epsilon) * weight[i].
//
// One threadgroup normalizes one vector. Each thread sums the squares of a strided share of the elements, the simdgroups
// reduce with `simd_sum`, and the partial sums are added up in threadgroup memory. The weight is the F32 tensor of the file,
// bound at its first byte. `out` must not be `x`.

kernel void rmsnorm(device const float *x      [[buffer(0)]],
                    device const float *weight [[buffer(1)]],
                    device float *out          [[buffer(2)]],
                    constant uint &count       [[buffer(3)]],
                    constant float &epsilon    [[buffer(4)]],
                    uint tid        [[thread_position_in_threadgroup]],
                    uint threads    [[threads_per_threadgroup]],
                    uint lane       [[thread_index_in_simdgroup]],
                    uint simdIndex  [[simdgroup_index_in_threadgroup]],
                    uint simdCount  [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];
    float sumOfSquares = 0.0f;
    for (uint i = tid; i < count; i += threads) sumOfSquares += x[i] * x[i];
    float total = threadgroup_sum(sumOfSquares, scratch, lane, simdIndex, simdCount);
    float scale = rsqrt(total / float(count) + epsilon);
    for (uint i = tid; i < count; i += threads) out[i] = x[i] * scale * weight[i];
}
