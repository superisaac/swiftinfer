// Rotary position embedding (course P015; plan convention C6), applied in place to a vector of `heads` heads.
//
// Pair `i` of the rotated features turns by the angle `position * base^(-2i/n)`. The CPU computes the cosines and sines of
// those angles in Double for the token's position and hands the Float results to the kernel, so a long context does not
// lose accuracy to a Float angle and the kernel stays two lines of arithmetic. Which two features form pair `i` is the
// convention, one kernel each:
//   rope_norm  adjacent features (2i, 2i + 1)           the `llama` architecture
//   rope_neox  features (i, i + rotated/2)              `olmoe`, `qwen2`, `qwen3`
// Features past the rotated ones are left as they are (partial rotary). The grid is (rotated / 2, heads), one thread per pair.

kernel void rope_norm(device float *x               [[buffer(0)]],
                      device const float *cosines   [[buffer(1)]],
                      device const float *sines     [[buffer(2)]],
                      constant uint &headDimension  [[buffer(3)]],
                      constant uint &pairs          [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint pair = gid.x, head = gid.y;
    if (pair >= pairs) return;
    uint first = head * headDimension + 2 * pair;
    float a = x[first], b = x[first + 1];
    x[first] = a * cosines[pair] - b * sines[pair];
    x[first + 1] = a * sines[pair] + b * cosines[pair];
}

kernel void rope_neox(device float *x               [[buffer(0)]],
                      device const float *cosines   [[buffer(1)]],
                      device const float *sines     [[buffer(2)]],
                      constant uint &headDimension  [[buffer(3)]],
                      constant uint &pairs          [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    uint pair = gid.x, head = gid.y;
    if (pair >= pairs) return;
    uint first = head * headDimension + pair;
    uint second = first + pairs;
    float a = x[first], b = x[second];
    x[first] = a * cosines[pair] - b * sines[pair];
    x[second] = a * sines[pair] + b * cosines[pair];
}
