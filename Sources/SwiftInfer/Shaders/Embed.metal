// Embedding lookup: one row of the token-embedding matrix, decoded to Float32 (course P013; plan 7.8).
//
// `table` is bound at the first byte of `token_embd.weight`, so row `token` starts `token * rowBytes` bytes in. One thread
// produces one feature. The token arrives as an argument: the CPU knows it when it encodes the step.

kernel void embed_row_f32(device const float *table [[buffer(0)]],
                          device float *out         [[buffer(1)]],
                          constant uint &token      [[buffer(2)]],
                          constant uint &columns    [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= columns) return;
    out[i] = table[ulong(token) * columns + i];
}

kernel void embed_row_f16(device const half *table [[buffer(0)]],
                          device float *out        [[buffer(1)]],
                          constant uint &token     [[buffer(2)]],
                          constant uint &columns   [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= columns) return;
    out[i] = float(table[ulong(token) * columns + i]);
}

kernel void embed_row_bf16(device const bfloat *table [[buffer(0)]],
                           device float *out          [[buffer(1)]],
                           constant uint &token       [[buffer(2)]],
                           constant uint &columns     [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= columns) return;
    out[i] = float(table[ulong(token) * columns + i]);
}

kernel void embed_row_q8_0(device const uchar *table [[buffer(0)]],
                           device float *out         [[buffer(1)]],
                           constant uint &token      [[buffer(2)]],
                           constant uint &columns    [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= columns) return;
    ulong rowBytes = ulong(columns / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES;
    device const uchar *block = table + ulong(token) * rowBytes + ulong(i / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES;
    float scale = float(*reinterpret_cast<device const half *>(block));
    out[i] = scale * float(*reinterpret_cast<device const char *>(block + 2 + i % Q8_0_BLOCK_WEIGHTS));
}
