// Probe kernels behind `swiftinfer metal-info` (plan M0; course lessons P001 and P006).
// They measure the machine; they are not part of the model.

// y[i] = x[i] + 1. The smallest possible "does the GPU compute correctly" check.
kernel void add_one(device const float *x [[buffer(0)]],
                    device float *y       [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    y[i] = x[i] + 1.0f;
}

// Streams `count` uint4 values (16 bytes each) and XOR-folds them into one partial result per thread.
//
// Grid-stride loop: thread g reads elements g, g + threads, g + 2 * threads, and so on. Neighboring threads
// read neighboring 16-byte words, so one simdgroup of 32 threads reads 512 contiguous bytes per step, which
// is what the memory system likes. XOR keeps the loads alive (the compiler cannot discard them) and is
// associative, so the XOR of all partial results equals the XOR of the whole buffer. The CPU checks that.
kernel void read_xor(device const uint4 *src [[buffer(0)]],
                     device uint *partial    [[buffer(1)]],
                     constant uint &count    [[buffer(2)]],
                     uint gid     [[thread_position_in_grid]],
                     uint threads [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < count; i += threads) {
        acc ^= src[i];
    }
    partial[gid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

// counter[0] += 1, from one thread. Dispatched many times inside one serial encoder it measures the cost of a
// dependent dispatch, and the final counter proves each dispatch saw the previous one's write.
kernel void bump(device uint *counter [[buffer(0)]]) {
    counter[0] += 1;
}
