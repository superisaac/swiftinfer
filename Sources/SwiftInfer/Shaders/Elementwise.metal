// The two element-wise kernels of a decoder block, one thread per element (course P008 and P011).

// out[i] = silu(gate[i]) * up[i], with silu(g) = g / (1 + e^-g).
kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up   [[buffer(1)]],
                   device float *out        [[buffer(2)]],
                   constant uint &count     [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float g = gate[i];
    out[i] = g / (1.0f + exp(-g)) * up[i];
}

// x[i] += y[i]: the residual connection. `x` is the residual stream and is updated in place.
kernel void add_residual(device float *x       [[buffer(0)]],
                         device const float *y [[buffer(1)]],
                         constant uint &count  [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    x[i] += y[i];
}
