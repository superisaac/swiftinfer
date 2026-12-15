// Matrix-vector product, y = W x (course P004; plan 7.8): the kernel that decides how fast a token is generated, because a
// decode step reads every weight once.
//
// W is bound at the first byte of its tensor, in the format of the file (plan D2 and C1): `rows` rows of `columns` weights,
// the columns contiguous. One simdgroup (32 lanes) computes one output row, and a threadgroup holds four simdgroups, so the
// host dispatches ceil(rows / 4) threadgroups of 128 threads (`GEMV_ROWS_PER_GROUP`, in Common.metal). A simdgroup that has no
// row returns as a whole, so `simd_sum` is never called by only some of its lanes.
//
// This is the readable baseline: lane `l` reads weight `l` of every 32-weight step and the lanes are added with `simd_sum`.
// M9 measures it against the memory roofline and tunes it (vector loads, several rows per simdgroup).

kernel void gemv_f32(device const float *weights [[buffer(0)]],
                     device const float *x       [[buffer(1)]],
                     device float *y             [[buffer(2)]],
                     constant uint &rows         [[buffer(3)]],
                     constant uint &columns      [[buffer(4)]],
                     uint group     [[threadgroup_position_in_grid]],
                     uint simdIndex [[simdgroup_index_in_threadgroup]],
                     uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const float *line = weights + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += line[c] * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_f16(device const half *weights [[buffer(0)]],
                     device const float *x      [[buffer(1)]],
                     device float *y            [[buffer(2)]],
                     constant uint &rows        [[buffer(3)]],
                     constant uint &columns     [[buffer(4)]],
                     uint group     [[threadgroup_position_in_grid]],
                     uint simdIndex [[simdgroup_index_in_threadgroup]],
                     uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const half *line = weights + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_bf16(device const bfloat *weights [[buffer(0)]],
                      device const float *x        [[buffer(1)]],
                      device float *y              [[buffer(2)]],
                      constant uint &rows          [[buffer(3)]],
                      constant uint &columns       [[buffer(4)]],
                      uint group     [[threadgroup_position_in_grid]],
                      uint simdIndex [[simdgroup_index_in_threadgroup]],
                      uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    device const bfloat *line = weights + ulong(row) * columns;
    float sum = 0.0f;
    for (uint c = lane; c < columns; c += 32) sum += float(line[c]) * x[c];
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

// Q8_0 (plan C3): a row is columns/32 blocks of 34 bytes. Lane `l` takes weight `l` of every block: the scale is the same
// two bytes for all lanes, the quant is its own byte. Block starts are even (34 bytes, from a 32-byte aligned tensor), so the
// half-precision scale is always read from an aligned address.
kernel void gemv_q8_0(device const uchar *weights [[buffer(0)]],
                      device const float *x       [[buffer(1)]],
                      device float *y             [[buffer(2)]],
                      constant uint &rows         [[buffer(3)]],
                      constant uint &columns      [[buffer(4)]],
                      uint group     [[threadgroup_position_in_grid]],
                      uint simdIndex [[simdgroup_index_in_threadgroup]],
                      uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / Q8_0_BLOCK_WEIGHTS;
    device const uchar *line = weights + ulong(row) * blocks * Q8_0_BLOCK_BYTES;
    float sum = 0.0f;
    // Four blocks at a time: each lane loads four quants (char4) of the block its lane group owns, and the lanes cover
    // 128 weights. The scalar tail handles a row whose columns are not a multiple of 128.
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
