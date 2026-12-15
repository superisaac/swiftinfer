// Matrix-matrix products of the batched step: the weights are read once and applied to every vector of the batch
// (M13; plan 7.12 and decision D18; course P005 and P045).
//
// A decode step is bound by what it reads: every weight once, to make one token. With a batch of tokens the same read can make
// all of them, so the weights, which are the bytes of a step, are shared by the whole batch. `gemv_*_batch` is the GEMV of
// Gemv.metal and Quantized.metal with `GEMV_TILE` accumulators per lane instead of one: a lane loads a weight (a block's scale
// and its quants) once and multiplies it by the same features of up to eight vectors. Three things are kept as they were:
//   - the lane-to-weight mapping, the loops, and the grouping of every sum, so the sum of vector `b` is the single-token kernel's
//     sum for that vector, operation for operation, and the result is the same bit for bit;
//   - one simdgroup per output row, four per threadgroup of 128 threads;
//   - the 64-bit row offsets.
// What is new is the second grid dimension. The grid is (ceil(rows / 4), ceil(batch / GEMV_TILE)): a batch of more vectors than a
// tile is covered by more threadgroups in y, and the dispatch count of a step stays the same whatever the batch. Each tile reads
// the weights again (from the caches, when the tiles run together); a real GEMM would keep a bigger tile in registers and is the
// next step (P005), after this has been measured.
//
// The tile is a function constant (Common.metal), 1, 2, 4 or 8, that the host picks for the batch (`StepEncoder.gemvTile`). A tile that
// is a variable needs a guard on every vector (`if (b < tile)`) and keeps the accumulators out of registers; that kernel took two to
// three times as long as the single-token GEMV at a batch of one (measured, M2 Max), which would make batching a loss for a lone
// request. With a constant tile the loops unroll, the guards are gone, and a batch of one costs what `gemv_*` costs. The arrays are
// always GEMV_BATCH_MAX long: the entries past the tile are never used, and the compiler drops them.
//
// A tile at the end of a batch may have fewer than GEMV_TILE vectors. Its missing vectors read the batch's last vector instead (so
// that no load goes past `x`), compute what that vector computes, and store nothing.
//
// `x` holds `batch` vectors of `columns` features, `y` receives `batch` vectors of `rows` outputs, both row-major.

kernel void gemv_f32_batch(device const float *weights [[buffer(0)]],
                           device const float *x       [[buffer(1)]],
                           device float *y             [[buffer(2)]],
                           constant uint &rows         [[buffer(3)]],
                           constant uint &columns      [[buffer(4)]],
                           constant uint &batch        [[buffer(5)]],
                           uint2 group    [[threadgroup_position_in_grid]],
                           uint simdIndex [[simdgroup_index_in_threadgroup]],
                           uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const float *line = weights + ulong(row) * columns;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    for (uint c = lane; c < columns; c += 32) {
        float weight = line[c];
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) sums[b] += weight * inputs[b][c];
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

kernel void gemv_f16_batch(device const half *weights [[buffer(0)]],
                           device const float *x      [[buffer(1)]],
                           device float *y            [[buffer(2)]],
                           constant uint &rows        [[buffer(3)]],
                           constant uint &columns     [[buffer(4)]],
                           constant uint &batch       [[buffer(5)]],
                           uint2 group    [[threadgroup_position_in_grid]],
                           uint simdIndex [[simdgroup_index_in_threadgroup]],
                           uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const half *line = weights + ulong(row) * columns;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    for (uint c = lane; c < columns; c += 32) {
        float weight = float(line[c]);
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) sums[b] += weight * inputs[b][c];
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

kernel void gemv_bf16_batch(device const bfloat *weights [[buffer(0)]],
                            device const float *x        [[buffer(1)]],
                            device float *y              [[buffer(2)]],
                            constant uint &rows          [[buffer(3)]],
                            constant uint &columns       [[buffer(4)]],
                            constant uint &batch         [[buffer(5)]],
                            uint2 group    [[threadgroup_position_in_grid]],
                            uint simdIndex [[simdgroup_index_in_threadgroup]],
                            uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const bfloat *line = weights + ulong(row) * columns;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    for (uint c = lane; c < columns; c += 32) {
        float weight = float(line[c]);
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) sums[b] += weight * inputs[b][c];
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

// Q8_0: the main loop is gemv_q8_0's, four blocks per iteration with a char4 of quants per lane; the scale and the quants are
// loaded once and applied to each vector's float4. The scalar tail handles a row whose columns are not a multiple of 128.
kernel void gemv_q8_0_batch(device const uchar *weights [[buffer(0)]],
                            device const float *x       [[buffer(1)]],
                            device float *y             [[buffer(2)]],
                            constant uint &rows         [[buffer(3)]],
                            constant uint &columns      [[buffer(4)]],
                            constant uint &batch        [[buffer(5)]],
                            uint2 group    [[threadgroup_position_in_grid]],
                            uint simdIndex [[simdgroup_index_in_threadgroup]],
                            uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / Q8_0_BLOCK_WEIGHTS;
    device const uchar *line = weights + ulong(row) * blocks * Q8_0_BLOCK_BYTES;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        char4 quant = *reinterpret_cast<device const char4 *>(block + 2 + laneByte * 4);
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) {
                float4 v = *reinterpret_cast<device const float4 *>(inputs[b] + base + lane * 4);
                sums[b] += scale * (float(quant.x) * v.x + float(quant.y) * v.y + float(quant.z) * v.z + float(quant.w) * v.w);
            }
        }
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        float quant = float(*reinterpret_cast<device const char *>(block + 2 + (c & 31)));
        float weight = scale * quant;
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) sums[b] += weight * inputs[b][c];
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

// Q4_0: gemv_q4_0's loop (C4: weight j in the low nibble of byte j, weight j + 16 in its high nibble), the four nibbles of a lane
// unpacked once and applied to each vector.
kernel void gemv_q4_0_batch(device const uchar *weights [[buffer(0)]],
                            device const float *x       [[buffer(1)]],
                            device float *y             [[buffer(2)]],
                            constant uint &rows         [[buffer(3)]],
                            constant uint &columns      [[buffer(4)]],
                            constant uint &batch        [[buffer(5)]],
                            uint2 group    [[threadgroup_position_in_grid]],
                            uint simdIndex [[simdgroup_index_in_threadgroup]],
                            uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / 32;
    device const uchar *line = weights + ulong(row) * blocks * 18;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar2 packed = *reinterpret_cast<device const uchar2 *>(block + 2 + laneByte * 2);
        uint start = base + (lane >> 3) * 32 + laneByte * 2;
        float low0 = float(int(packed.x & 0x0F) - 8);
        float high0 = float(int(packed.x >> 4) - 8);
        float low1 = float(int(packed.y & 0x0F) - 8);
        float high1 = float(int(packed.y >> 4) - 8);
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) {
                device const float *v = inputs[b];
                sums[b] += scale * (low0 * v[start] + high0 * v[start + 16] + low1 * v[start + 1] + high1 * v[start + 17]);
            }
        }
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar packed = block[2 + (c & 31) % 16];
        int quant = (c & 31) < 16 ? int(packed & 0x0F) : int(packed >> 4);
        float weight = scale * float(quant - 8);
        #pragma unroll
        for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
            if (b < GEMV_TILE) sums[b] += weight * inputs[b][c];
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

// Q6_K (the output head of the Q4_0 OLMoE file): gemv_q6_K's loop, the four dequantized weights of a lane and chunk worked out once.
kernel void gemv_q6_K_batch(device const uchar *weights [[buffer(0)]],
                            device const float *x       [[buffer(1)]],
                            device float *y             [[buffer(2)]],
                            constant uint &rows         [[buffer(3)]],
                            constant uint &columns      [[buffer(4)]],
                            constant uint &batch        [[buffer(5)]],
                            uint2 group    [[threadgroup_position_in_grid]],
                            uint simdIndex [[simdgroup_index_in_threadgroup]],
                            uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / 256;
    device const uchar *line = weights + ulong(row) * blocks * 210;
    uint group16 = lane / 16;
    uint first = group.y * GEMV_TILE;
    float sums[GEMV_BATCH_MAX];
    device const float *inputs[GEMV_BATCH_MAX];
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        sums[b] = 0.0f;
        inputs[b] = x + ulong(min(first + b, batch - 1)) * columns;
    }
    for (uint blockIndex = 0; blockIndex < blocks; ++blockIndex) {
        device const uchar *block = line + ulong(blockIndex) * 210;
        float d = float(*reinterpret_cast<device const half *>(block + 208));
        for (uint chunk = 0; chunk < 2; ++chunk) {
            device const uchar *ql = block + chunk * 64;
            device const uchar *qh = block + 128 + chunk * 32;
            device const uchar *sc = block + 192 + chunk * 8;
            uint qhByte = uint(qh[lane]);
            uint ql0 = uint(ql[lane]);
            uint ql32 = uint(ql[lane + 32]);
            int q1 = int((ql0 & 0x0F) | ((qhByte & 3) << 4)) - 32;
            int q2 = int((ql32 & 0x0F) | (((qhByte >> 2) & 3) << 4)) - 32;
            int q3 = int((ql0 >> 4) | (((qhByte >> 4) & 3) << 4)) - 32;
            int q4 = int((ql32 >> 4) | (((qhByte >> 6) & 3) << 4)) - 32;
            float s0 = float(*reinterpret_cast<device const char *>(sc + group16 + 0));
            float s2 = float(*reinterpret_cast<device const char *>(sc + group16 + 2));
            float s4 = float(*reinterpret_cast<device const char *>(sc + group16 + 4));
            float s6 = float(*reinterpret_cast<device const char *>(sc + group16 + 6));
            float w1 = s0 * float(q1);
            float w2 = s2 * float(q2);
            float w3 = s4 * float(q3);
            float w4 = s6 * float(q4);
            uint offset = blockIndex * 256 + chunk * 128 + lane;
            #pragma unroll
            for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
                if (b < GEMV_TILE) {
                    device const float *v = inputs[b];
                    sums[b] += d * (w1 * v[offset + 0] + w2 * v[offset + 32] + w3 * v[offset + 64] + w4 * v[offset + 96]);
                }
            }
        }
    }
    #pragma unroll
    for (uint b = 0; b < GEMV_BATCH_MAX; ++b) {
        if (b < GEMV_TILE) {
            float total = simd_sum(sums[b]);
            if (lane == 0 && first + b < batch) y[ulong(first + b) * rows + row] = total;
        }
    }
}

// MARK: Experts

// `gemv_*_experts` for a batch: one threadgroup row of the grid per (item, selected expert) pair, `pair = item * used + slot`.
// The expert's id is read on the GPU from `ids[pair]` (the router wrote it, `used` per item), and the slab starts `id * slabBytes`
// bytes into the tensor, in 64-bit. The input of the pair is `x + item * itemStride + slot * slotStride` floats: the gate and up
// projections read the item's normalized vector (`slotStride` 0), the down projection reads the pair's own hidden vector. The
// output of the pair is row `pair` of `y`. Each pair's sum is the single-token expert kernel's, so a token's experts give the same
// bits whatever else is in the batch. Two tokens that pick the same expert read its slab twice: sharing it is the grouped
// (token-sorted) form that the plan leaves for later (7.7).
//
// Grid: (ceil(rowsPerExpert / 4), batch * used).

kernel void gemv_f32_experts_batch(device const float *weights [[buffer(0)]],
                                   device const float *x       [[buffer(1)]],
                                   device float *y             [[buffer(2)]],
                                   constant uint &rows         [[buffer(3)]],
                                   constant uint &columns      [[buffer(4)]],
                                   device const uint *ids      [[buffer(5)]],
                                   constant uint &used         [[buffer(6)]],
                                   constant ulong &slabBytes   [[buffer(7)]],
                                   constant uint &itemStride   [[buffer(8)]],
                                   constant uint &slotStride   [[buffer(9)]],
                                   uint2 group    [[threadgroup_position_in_grid]],
                                   uint simdIndex [[simdgroup_index_in_threadgroup]],
                                   uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint pair = group.y;
    uint item = pair / used;
    uint slot = pair - item * used;
    device const float *input = x + ulong(item) * itemStride + ulong(slot) * slotStride;
    ulong base = ulong(ids[pair]) * slabBytes;
    device const float *line = (device const float *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += line[c] * input[c];
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(pair) * rows + row] = sum;
}

kernel void gemv_f16_experts_batch(device const half *weights [[buffer(0)]],
                                   device const float *x      [[buffer(1)]],
                                   device float *y            [[buffer(2)]],
                                   constant uint &rows        [[buffer(3)]],
                                   constant uint &columns     [[buffer(4)]],
                                   device const uint *ids     [[buffer(5)]],
                                   constant uint &used        [[buffer(6)]],
                                   constant ulong &slabBytes  [[buffer(7)]],
                                   constant uint &itemStride  [[buffer(8)]],
                                   constant uint &slotStride  [[buffer(9)]],
                                   uint2 group    [[threadgroup_position_in_grid]],
                                   uint simdIndex [[simdgroup_index_in_threadgroup]],
                                   uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint pair = group.y;
    uint item = pair / used;
    uint slot = pair - item * used;
    device const float *input = x + ulong(item) * itemStride + ulong(slot) * slotStride;
    ulong base = ulong(ids[pair]) * slabBytes;
    device const half *line = (device const half *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * input[c];
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(pair) * rows + row] = sum;
}

kernel void gemv_bf16_experts_batch(device const bfloat *weights [[buffer(0)]],
                                    device const float *x        [[buffer(1)]],
                                    device float *y              [[buffer(2)]],
                                    constant uint &rows          [[buffer(3)]],
                                    constant uint &columns       [[buffer(4)]],
                                    device const uint *ids       [[buffer(5)]],
                                    constant uint &used          [[buffer(6)]],
                                    constant ulong &slabBytes    [[buffer(7)]],
                                    constant uint &itemStride    [[buffer(8)]],
                                    constant uint &slotStride    [[buffer(9)]],
                                    uint2 group    [[threadgroup_position_in_grid]],
                                    uint simdIndex [[simdgroup_index_in_threadgroup]],
                                    uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint pair = group.y;
    uint item = pair / used;
    uint slot = pair - item * used;
    device const float *input = x + ulong(item) * itemStride + ulong(slot) * slotStride;
    ulong base = ulong(ids[pair]) * slabBytes;
    device const bfloat *line = (device const bfloat *)((device const uchar *)weights + base) + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * input[c];
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(pair) * rows + row] = sum;
}

kernel void gemv_q8_0_experts_batch(device const uchar *weights [[buffer(0)]],
                                    device const float *x       [[buffer(1)]],
                                    device float *y             [[buffer(2)]],
                                    constant uint &rows         [[buffer(3)]],
                                    constant uint &columns      [[buffer(4)]],
                                    device const uint *ids      [[buffer(5)]],
                                    constant uint &used         [[buffer(6)]],
                                    constant ulong &slabBytes   [[buffer(7)]],
                                    constant uint &itemStride   [[buffer(8)]],
                                    constant uint &slotStride   [[buffer(9)]],
                                    uint2 group    [[threadgroup_position_in_grid]],
                                    uint simdIndex [[simdgroup_index_in_threadgroup]],
                                    uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint pair = group.y;
    uint item = pair / used;
    uint slot = pair - item * used;
    device const float *input = x + ulong(item) * itemStride + ulong(slot) * slotStride;
    uint blocks = columns / Q8_0_BLOCK_WEIGHTS;
    ulong weightBase = ulong(ids[pair]) * slabBytes;
    device const uchar *line = weights + weightBase + ulong(row) * blocks * Q8_0_BLOCK_BYTES;
    float sum = 0.0f;
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        char4 quant = *reinterpret_cast<device const char4 *>(block + 2 + laneByte * 4);
        float4 v = *reinterpret_cast<device const float4 *>(input + base + lane * 4);
        sum += scale * (float(quant.x) * v.x + float(quant.y) * v.y + float(quant.z) * v.z + float(quant.w) * v.w);
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * Q8_0_BLOCK_BYTES;
        float scale = float(*reinterpret_cast<device const half *>(block));
        float quant = float(*reinterpret_cast<device const char *>(block + 2 + (c & 31)));
        sum += scale * quant * input[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(pair) * rows + row] = sum;
}

kernel void gemv_q4_0_experts_batch(device const uchar *weights [[buffer(0)]],
                                    device const float *x       [[buffer(1)]],
                                    device float *y             [[buffer(2)]],
                                    constant uint &rows         [[buffer(3)]],
                                    constant uint &columns      [[buffer(4)]],
                                    device const uint *ids      [[buffer(5)]],
                                    constant uint &used         [[buffer(6)]],
                                    constant ulong &slabBytes   [[buffer(7)]],
                                    constant uint &itemStride   [[buffer(8)]],
                                    constant uint &slotStride   [[buffer(9)]],
                                    uint2 group    [[threadgroup_position_in_grid]],
                                    uint simdIndex [[simdgroup_index_in_threadgroup]],
                                    uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group.x * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint pair = group.y;
    uint item = pair / used;
    uint slot = pair - item * used;
    device const float *input = x + ulong(item) * itemStride + ulong(slot) * slotStride;
    uint blocks = columns / 32;
    device const uchar *raw = (device const uchar *)weights + ulong(ids[pair]) * slabBytes;
    device const uchar *line = raw + ulong(row) * blocks * 18;
    float sum = 0.0f;
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar2 packed = *reinterpret_cast<device const uchar2 *>(block + 2 + laneByte * 2);
        uint start = base + (lane >> 3) * 32 + laneByte * 2;
        sum += scale * (float(int(packed.x & 0x0F) - 8) * input[start]
                        + float(int(packed.x >> 4) - 8) * input[start + 16]
                        + float(int(packed.y & 0x0F) - 8) * input[start + 1]
                        + float(int(packed.y >> 4) - 8) * input[start + 17]);
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar packed = block[2 + (c & 31) % 16];
        int quant = (c & 31) < 16 ? int(packed & 0x0F) : int(packed >> 4);
        sum += scale * float(quant - 8) * input[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(pair) * rows + row] = sum;
}
