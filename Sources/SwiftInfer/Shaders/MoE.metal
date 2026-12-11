// Mixture-of-experts kernels (no course lesson; plan sections 4.4, 7.7 and 7.8).
//
// Three pieces are needed beyond the dense kernels:
//   moe_router_topk   softmax over every expert, then k rounds of arg-max, with the host-sized probabilities in threadgroup
//                     memory so that the k-th round does not recompute 64 exponentials. Ties go to the lower expert id, as on
//                     the CPU. One thread does the selection; 64 experts and 8 rounds are nothing next to a token's weights.
//   gemv_*_experts    the dense GEMV with one more indirection: the expert id comes from a buffer, so the CPU does not have to
//                     read the router and re-encode sixteen dispatches per token (decision D8).
//   moe_combine       out = Σ w[k] · expert_out[k], before the residual add.
//
// The expert id is read on the GPU and the slab byte offset is `id * slabBytes`, in 64-bit. `ids` is UInt32 and is bound at the
// layer's slot of the trace buffer, which is how one buffer serves every layer without a CPU round trip.

kernel void moe_router_topk(device const float *logits      [[buffer(0)]],
                            device uint *ids                [[buffer(1)]],
                            device float *weights           [[buffer(2)]],
                            constant uint &expertCount      [[buffer(3)]],
                            constant uint &usedCount        [[buffer(4)]],
                            constant uint &renormalize      [[buffer(5)]],
                            constant float &scale           [[buffer(6)]],
                            threadgroup float *probabilities [[threadgroup(0)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    float largest = -INFINITY;
    for (uint e = 0; e < expertCount; ++e) largest = max(largest, logits[e]);
    float total = 0.0f;
    for (uint e = 0; e < expertCount; ++e) {
        probabilities[e] = exp(logits[e] - largest);
        total += probabilities[e];
    }
    for (uint e = 0; e < expertCount; ++e) probabilities[e] /= total;

    for (uint k = 0; k < usedCount; ++k) {
        uint best = 0;
        float bestProbability = -1.0f;
        for (uint e = 0; e < expertCount; ++e) {
            // Strict comparison, scanning upwards: an equal probability keeps the lower id, as `cpuRoute` does.
            if (probabilities[e] > bestProbability) {
                bestProbability = probabilities[e];
                best = e;
            }
        }
        ids[k] = best;
        weights[k] = bestProbability;
        probabilities[best] = -1.0f;
    }
    // The order matches `cpuRoute`: renormalize the probabilities, then apply the scale.
    if (renormalize != 0) {
        float selected = 0.0f;
        for (uint k = 0; k < usedCount; ++k) selected += weights[k];
        float divisor = max(selected, 6.103515625e-5f);
        for (uint k = 0; k < usedCount; ++k) weights[k] /= divisor;
    }
    if (scale != 0.0f && scale != 1.0f) {
        for (uint k = 0; k < usedCount; ++k) weights[k] *= scale;
    }
}

kernel void moe_combine(device const float *expertOutputs [[buffer(0)]],
                        device const float *weights       [[buffer(1)]],
                        device float *out                 [[buffer(2)]],
                        constant uint &count              [[buffer(3)]],
                        constant uint &usedCount          [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float total = 0.0f;
    for (uint k = 0; k < usedCount; ++k) total += weights[k] * expertOutputs[k * count + i];
    out[i] = total;
}

kernel void gemv_f32_experts(device const float *weights [[buffer(0)]],
                             device const float *x       [[buffer(1)]],
                             device float *y             [[buffer(2)]],
                             constant uint &rows         [[buffer(3)]],
                             constant uint &columns      [[buffer(4)]],
                             device const uint *ids      [[buffer(5)]],
                             constant uint &slot         [[buffer(6)]],
                             constant ulong &slabBytes   [[buffer(7)]],
                             uint group     [[threadgroup_position_in_grid]],
                             uint simdIndex [[simdgroup_index_in_threadgroup]],
                             uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    ulong base = ulong(ids[slot]) * slabBytes;
    device const float *line = (device const float *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += line[c] * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_f16_experts(device const half *weights [[buffer(0)]],
                             device const float *x      [[buffer(1)]],
                             device float *y            [[buffer(2)]],
                             constant uint &rows        [[buffer(3)]],
                             constant uint &columns     [[buffer(4)]],
                             device const uint *ids     [[buffer(5)]],
                             constant uint &slot        [[buffer(6)]],
                             constant ulong &slabBytes  [[buffer(7)]],
                             uint group     [[threadgroup_position_in_grid]],
                             uint simdIndex [[simdgroup_index_in_threadgroup]],
                             uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    ulong base = ulong(ids[slot]) * slabBytes;
    device const half *line = (device const half *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_bf16_experts(device const bfloat *weights [[buffer(0)]],
                              device const float *x        [[buffer(1)]],
                              device float *y              [[buffer(2)]],
                              constant uint &rows          [[buffer(3)]],
                              constant uint &columns       [[buffer(4)]],
                              device const uint *ids       [[buffer(5)]],
                              constant uint &slot          [[buffer(6)]],
                              constant ulong &slabBytes    [[buffer(7)]],
                              uint group     [[threadgroup_position_in_grid]],
                              uint simdIndex [[simdgroup_index_in_threadgroup]],
                              uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    ulong base = ulong(ids[slot]) * slabBytes;
    device const bfloat *line = (device const bfloat *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_q8_0_experts(device const uchar *weights [[buffer(0)]],
                              device const float *x        [[buffer(1)]],
                              device float *y              [[buffer(2)]],
                              constant uint &rows          [[buffer(3)]],
                              constant uint &columns       [[buffer(4)]],
                              device const uint *ids       [[buffer(5)]],
                              constant uint &slot          [[buffer(6)]],
                              constant ulong &slabBytes    [[buffer(7)]],
                              uint group     [[threadgroup_position_in_grid]],
                              uint simdIndex [[simdgroup_index_in_threadgroup]],
                              uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / Q8_0_BLOCK_WEIGHTS;
    ulong weightBase = ulong(ids[slot]) * slabBytes;
    device const uchar *line = weights + weightBase + ulong(row) * blocks * Q8_0_BLOCK_BYTES;
    float sum = 0.0f;
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        char4 quant = *reinterpret_cast<device const char4 *>(block + 2 + laneByte * 4);
        float4 v = *reinterpret_cast<device const float4 *>(x + base + lane * 4);
        sum += scale * (float(quant.x) * v.x + float(quant.y) * v.y + float(quant.z) * v.z + float(quant.w) * v.w);
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        float quant = float(*reinterpret_cast<device const char *>(block + 2 + (c & 31)));
        sum += scale * quant * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}
