// Q4_0 and Q6_K matrix-vector products (course P029 to P034; plan C4 and C5, sections 7.2 and 7.8; M9).
//
// Q4_0 is the format of the 3.66 GiB OLMoE file's matrices: 18 bytes per 32 weights, an fp16 scale and 16 bytes of nibbles,
// weight j in the low nibble of byte j and weight j+16 in its high nibble (C4). Q6_K is the format of that file's output head
// (C10): 210 bytes per 256 weights, 128 low-nibble bytes, 64 high-2-bit bytes, 16 int8 scales and one fp16 d. The CPU decoders
// are the oracle (Formats/RowDecoding.swift), and llama.cpp's dequantize_row_q6_K is the source of the Q6_K loop.

kernel void gemv_q4_0(device const uchar *weights [[buffer(0)]],
                      device const float *x       [[buffer(1)]],
                      device float *y             [[buffer(2)]],
                      constant uint &rows         [[buffer(3)]],
                      constant uint &columns      [[buffer(4)]],
                      uint group     [[threadgroup_position_in_grid]],
                      uint simdIndex [[simdgroup_index_in_threadgroup]],
                      uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / 32;
    device const uchar *line = weights + ulong(row) * blocks * 18;
    float sum = 0.0f;
    // Four blocks per iteration, eight lanes each: a lane loads two packed bytes (four weights, two low nibbles and the two
    // high nibbles 16 positions on). The scalar tail handles a row whose columns are not a multiple of 128.
    uint full = columns & ~127u;
    for (uint base = 0; base < full; base += 128) {
        uint blockIndex = (base >> 5) + (lane >> 3);
        uint laneByte = lane & 7;
        device const uchar *block = line + ulong(blockIndex) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar2 packed = *reinterpret_cast<device const uchar2 *>(block + 2 + laneByte * 2);
        uint start = base + (lane >> 3) * 32 + laneByte * 2;
        sum += scale * (float(int(packed.x & 0x0F) - 8) * x[start]
                        + float(int(packed.x >> 4) - 8) * x[start + 16]
                        + float(int(packed.y & 0x0F) - 8) * x[start + 1]
                        + float(int(packed.y >> 4) - 8) * x[start + 17]);
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar packed = block[2 + (c & 31) % 16];
        int quant = (c & 31) < 16 ? int(packed & 0x0F) : int(packed >> 4);
        sum += scale * float(quant - 8) * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_q6_K(device const uchar *weights [[buffer(0)]],
                      device const float *x       [[buffer(1)]],
                      device float *y             [[buffer(2)]],
                      constant uint &rows         [[buffer(3)]],
                      constant uint &columns      [[buffer(4)]],
                      uint group     [[threadgroup_position_in_grid]],
                      uint simdIndex [[simdgroup_index_in_threadgroup]],
                      uint lane      [[thread_index_in_simdgroup]]) {
    uint row = group * GEMV_ROWS_PER_GROUP + simdIndex;
    if (row >= rows) return;
    uint blocks = columns / 256;
    device const uchar *line = weights + ulong(row) * blocks * 210;
    uint group16 = lane / 16;                      // 0 or 1: which scale of the 8 in a half belongs to this lane
    float sum = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar *block = line + ulong(b) * 210;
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
            uint offset = b * 256 + chunk * 128 + lane;
            sum += d * (s0 * float(q1) * x[offset + 0] + s2 * float(q2) * x[offset + 32]
                        + s4 * float(q3) * x[offset + 64] + s6 * float(q4) * x[offset + 96]);
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}

kernel void gemv_q4_0_experts(device const uchar *weights [[buffer(0)]],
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
    uint blocks = columns / 32;
    device const uchar *raw = (device const uchar *)weights + ulong(ids[slot]) * slabBytes;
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
        sum += scale * (float(int(packed.x & 0x0F) - 8) * x[start]
                        + float(int(packed.x >> 4) - 8) * x[start + 16]
                        + float(int(packed.y & 0x0F) - 8) * x[start + 1]
                        + float(int(packed.y >> 4) - 8) * x[start + 17]);
    }
    for (uint c = full + lane; c < columns; c += 32) {
        device const uchar *block = line + ulong(c >> 5) * 18;
        float scale = float(*reinterpret_cast<device const half *>(block));
        uchar packed = block[2 + (c & 31) % 16];
        int quant = (c & 31) < 16 ? int(packed & 0x0F) : int(packed >> 4);
        sum += scale * float(quant - 8) * x[c];
    }
    sum = simd_sum(sum);
    if (lane == 0) y[row] = sum;
}
