// The KV cache write and single-token attention over it (course P022, P023 and P018; plan 7.6 and 7.8).
//
// The cache is two Float32 buffers, `keys` and `values`, in one of the two orders of plan 7.6 (the default is head-major,
// `[layer][kvHead][position][headDimension]`). `KVLayout.offset` on the Swift side and the `slot`/`base` expressions below are
// the same sum of three strides, and a test makes them agree in both orders. The host passes the strides so that the M6 layout
// experiment needs no second kernel.

// Stores this token's key (already rotated) and value at `position` of `layer`, one thread per element of the
// `headCount * headDimension` vector. The append happens before attention, so the token attends to itself (P023).
kernel void kv_append(device const float *key      [[buffer(0)]],
                      device const float *value    [[buffer(1)]],
                      device float *keys           [[buffer(2)]],
                      device float *values         [[buffer(3)]],
                      constant uint &headCount     [[buffer(4)]],
                      constant uint &headDimension [[buffer(5)]],
                      constant uint &capacity      [[buffer(6)]],
                      constant uint &layer         [[buffer(7)]],
                      constant uint &position      [[buffer(8)]],
                      constant uint &headStride    [[buffer(9)]],
                      constant uint &positionStride[[buffer(10)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= headCount * headDimension) return;
    uint head = i / headDimension;
    uint feature = i % headDimension;
    ulong slot = ulong(layer) * headCount * capacity * headDimension
               + ulong(head) * headStride + ulong(position) * positionStride + feature;
    keys[slot] = key[i];
    values[slot] = value[i];
}

// The scores of one query head live in threadgroup memory, four bytes per visible position. The HOST sizes that memory for each
// dispatch (`setThreadgroupMemoryLength`, argument `scores` below) and the kernel declares no array for it. A static
// `threadgroup float scores[4096]` was the first version: 16,512 bytes with the reduction scratch, which is legal, but Metal's
// shader validation doubles the static threadgroup memory of the kernels it instruments (measured: a kernel of 8,192 bytes reports
// 16,384), so the kernel was over the 32 KiB limit and the debug layer aborted on every dispatch of it, whatever `visible` was.
// Memory that the host sizes is not doubled (measured up to 24,000 bytes under validation). The host still refuses more than 4096
// positions (16 KiB of the 32 KiB): a longer context is the feature of the online softmax of P019, which this version does not have.

// One threadgroup per query head. Grouped-query attention (C13): query head h reads KV head h / queriesPerKVHead.
//   1. every thread scores a strided share of the `visible` positions: scale * (query . key)
//   2. the largest score is found, and each score becomes exp(score - largest): the stable softmax of P009
//   3. every thread produces a strided share of the output features as the weighted sum of the values, divided by the sum
// `visible` is the position of the current token plus one: nothing past it is read, so no mask is needed.
kernel void attention_decode(device const float *query         [[buffer(0)]],
                             device const float *keys          [[buffer(1)]],
                             device const float *values        [[buffer(2)]],
                             device float *out                 [[buffer(3)]],
                             constant uint &headDimension      [[buffer(4)]],
                             constant uint &kvHeadCount        [[buffer(5)]],
                             constant uint &queriesPerKVHead   [[buffer(6)]],
                             constant uint &capacity           [[buffer(7)]],
                             constant uint &layer              [[buffer(8)]],
                             constant uint &visible            [[buffer(9)]],
                             constant float &scale             [[buffer(10)]],
                             constant uint &headStride        [[buffer(11)]],
                             constant uint &positionStride    [[buffer(12)]],
                             threadgroup float *scores         [[threadgroup(0)]],
                             uint head       [[threadgroup_position_in_grid]],
                             uint tid        [[thread_position_in_threadgroup]],
                             uint threads    [[threads_per_threadgroup]],
                             uint lane       [[thread_index_in_simdgroup]],
                             uint simdIndex  [[simdgroup_index_in_threadgroup]],
                             uint simdCount  [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];

    uint kvHead = head / queriesPerKVHead;
    // Position 0 of this layer and KV head; both orders share the layer stride and differ in the other two.
    ulong base = ulong(layer) * kvHeadCount * capacity * headDimension + ulong(kvHead) * headStride;
    device const float *q = query + head * headDimension;

    float largest = -INFINITY;
    for (uint p = tid; p < visible; p += threads) {
        device const float *k = keys + base + ulong(p) * positionStride;
        float dot = 0.0f;
        for (uint d = 0; d < headDimension; ++d) dot += q[d] * k[d];
        dot *= scale;
        scores[p] = dot;
        largest = max(largest, dot);
    }
    largest = threadgroup_max(largest, scratch, lane, simdIndex, simdCount);

    float sum = 0.0f;
    for (uint p = tid; p < visible; p += threads) {
        float numerator = exp(scores[p] - largest);
        scores[p] = numerator;
        sum += numerator;
    }
    sum = threadgroup_sum(sum, scratch, lane, simdIndex, simdCount);

    for (uint d = tid; d < headDimension; d += threads) {
        device const float *v = values + base + d;
        float total = 0.0f;
        for (uint p = 0; p < visible; ++p) total += scores[p] * v[ulong(p) * positionStride];
        out[head * headDimension + d] = total / sum;
    }
}
