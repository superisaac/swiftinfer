// The per-token kernels, for a batch of tokens (M13; plan 7.12 and decision D18; course P045).
//
// A batch is a list of `BatchItem`s (Common.metal): token, KV cache slot, position. Every activation of the step is a matrix of
// one row per item, row-major (`x[item][feature]`), and a kernel handles all rows in one dispatch, so a step costs the same number
// of dispatches whatever the size of the batch. That is where batching pays on a small model: the dispatches and the weights are
// paid once and shared by every row.
//
// The rule for every kernel here: for one row, the arithmetic is the single-token kernel's, in the same order. The loops, the
// reductions, the number of threads per threadgroup and the grouping of every sum are copied from the kernel they extend, and only
// the addressing gains a row. So the result for a row does not depend on the other rows or on how many there are, and the tests
// compare each row with the single-token kernel bit for bit. A change that reorders a sum in one and not the other breaks them.
//
// Each kernel names the kernel it extends. The element-wise ones (`swiglu`, `add_residual`) need no batch version: they work on
// `batch * width` elements as they are.

// MARK: Embedding

// `embed_row_*`: row `items[b].token` of the table into row `b` of `out`. Grid: (columns, batch).
kernel void embed_row_f32_batch(device const float *table     [[buffer(0)]],
                                device float *out             [[buffer(1)]],
                                device const BatchItem *items [[buffer(2)]],
                                constant uint &columns        [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= columns) return;
    out[ulong(gid.y) * columns + i] = table[ulong(items[gid.y].token) * columns + i];
}

kernel void embed_row_f16_batch(device const half *table      [[buffer(0)]],
                                device float *out             [[buffer(1)]],
                                device const BatchItem *items [[buffer(2)]],
                                constant uint &columns        [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= columns) return;
    out[ulong(gid.y) * columns + i] = float(table[ulong(items[gid.y].token) * columns + i]);
}

kernel void embed_row_bf16_batch(device const bfloat *table    [[buffer(0)]],
                                 device float *out             [[buffer(1)]],
                                 device const BatchItem *items [[buffer(2)]],
                                 constant uint &columns        [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= columns) return;
    out[ulong(gid.y) * columns + i] = float(table[ulong(items[gid.y].token) * columns + i]);
}

kernel void embed_row_q8_0_batch(device const uchar *table     [[buffer(0)]],
                                 device float *out             [[buffer(1)]],
                                 device const BatchItem *items [[buffer(2)]],
                                 constant uint &columns        [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= columns) return;
    ulong rowBytes = ulong(columns / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES;
    device const uchar *block = table + ulong(items[gid.y].token) * rowBytes + ulong(i / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES;
    float scale = float(*reinterpret_cast<device const half *>(block));
    out[ulong(gid.y) * columns + i] = scale * float(*reinterpret_cast<device const char *>(block + 2 + i % Q8_0_BLOCK_WEIGHTS));
}

kernel void embed_row_q4_0_batch(device const uchar *table     [[buffer(0)]],
                                 device float *out             [[buffer(1)]],
                                 device const BatchItem *items [[buffer(2)]],
                                 constant uint &columns        [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= columns) return;
    ulong rowBytes = ulong(columns / 32) * 18;
    device const uchar *block = table + ulong(items[gid.y].token) * rowBytes + ulong(i / 32) * 18;
    float scale = float(*reinterpret_cast<device const half *>(block));
    uchar packed = block[2 + (i % 32) % 16];
    int quant = (i % 32) < 16 ? int(packed & 0x0F) : int(packed >> 4);
    out[ulong(gid.y) * columns + i] = scale * float(quant - 8);
}

// MARK: Normalization

// `rmsnorm`: one threadgroup per row, `count` features each, the same threads and the same two reductions as the single-token
// kernel. Like it, it has no bounds guard: the grid is exactly `rows` threadgroups. `out` must not be `x`.
kernel void rmsnorm_batch(device const float *x      [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device float *out          [[buffer(2)]],
                          constant uint &count       [[buffer(3)]],
                          constant float &epsilon    [[buffer(4)]],
                          uint row        [[threadgroup_position_in_grid]],
                          uint tid        [[thread_position_in_threadgroup]],
                          uint threads    [[threads_per_threadgroup]],
                          uint lane       [[thread_index_in_simdgroup]],
                          uint simdIndex  [[simdgroup_index_in_threadgroup]],
                          uint simdCount  [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];
    device const float *input = x + ulong(row) * count;
    device float *output = out + ulong(row) * count;
    float sumOfSquares = 0.0f;
    for (uint i = tid; i < count; i += threads) sumOfSquares += input[i] * input[i];
    float total = threadgroup_sum(sumOfSquares, scratch, lane, simdIndex, simdCount);
    float scale = rsqrt(total / float(count) + epsilon);
    for (uint i = tid; i < count; i += threads) output[i] = input[i] * scale * weight[i];
}

// MARK: Rotary position embedding

// `rope_norm` and `rope_neox`: each item has its own position, so its own row of angles (`cosines[item][pair]`). The rotation of a
// row is the single-token kernel's. Grid: (pairs, heads, batch); `x` holds `batch` rows of `headCount * headDimension` features.
kernel void rope_norm_batch(device float *x               [[buffer(0)]],
                            device const float *cosines   [[buffer(1)]],
                            device const float *sines     [[buffer(2)]],
                            constant uint &headDimension  [[buffer(3)]],
                            constant uint &pairs          [[buffer(4)]],
                            constant uint &headCount      [[buffer(5)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint pair = gid.x, head = gid.y;
    if (pair >= pairs) return;
    device float *row = x + ulong(gid.z) * headCount * headDimension;
    device const float *rowCosines = cosines + ulong(gid.z) * pairs;
    device const float *rowSines = sines + ulong(gid.z) * pairs;
    uint first = head * headDimension + 2 * pair;
    float a = row[first], b = row[first + 1];
    row[first] = a * rowCosines[pair] - b * rowSines[pair];
    row[first + 1] = a * rowSines[pair] + b * rowCosines[pair];
}

kernel void rope_neox_batch(device float *x               [[buffer(0)]],
                            device const float *cosines   [[buffer(1)]],
                            device const float *sines     [[buffer(2)]],
                            constant uint &headDimension  [[buffer(3)]],
                            constant uint &pairs          [[buffer(4)]],
                            constant uint &headCount      [[buffer(5)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint pair = gid.x, head = gid.y;
    if (pair >= pairs) return;
    device float *row = x + ulong(gid.z) * headCount * headDimension;
    device const float *rowCosines = cosines + ulong(gid.z) * pairs;
    device const float *rowSines = sines + ulong(gid.z) * pairs;
    uint first = head * headDimension + pair;
    uint second = first + pairs;
    float a = row[first], b = row[second];
    row[first] = a * rowCosines[pair] - b * rowSines[pair];
    row[second] = a * rowSines[pair] + b * rowCosines[pair];
}

// MARK: The KV cache

// `kv_append`: every item's key and value go to its own slot and position of `layer`. One dispatch writes the whole batch, and the
// attention kernel that follows reads it, so a token of a prefill chunk finds the earlier tokens of its chunk in the cache. The
// strides are the layout's (`KVLayout`): from one slot to the next and from one layer to the next in elements (64-bit, a cache of
// several slots can pass 4 Gi elements), then from one head and from one position. Grid: (headCount * headDimension, batch).
kernel void kv_append_batch(device const float *key        [[buffer(0)]],
                            device const float *value      [[buffer(1)]],
                            device float *keys             [[buffer(2)]],
                            device float *values           [[buffer(3)]],
                            device const BatchItem *items  [[buffer(4)]],
                            constant uint &headCount       [[buffer(5)]],
                            constant uint &headDimension   [[buffer(6)]],
                            constant uint &layer           [[buffer(7)]],
                            constant ulong &slotStride     [[buffer(8)]],
                            constant ulong &layerStride    [[buffer(9)]],
                            constant uint &headStride      [[buffer(10)]],
                            constant uint &positionStride  [[buffer(11)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= headCount * headDimension) return;
    BatchItem item = items[gid.y];
    uint head = i / headDimension;
    uint feature = i % headDimension;
    ulong slot = ulong(item.slot) * slotStride + ulong(layer) * layerStride
               + ulong(head) * headStride + ulong(item.position) * positionStride + feature;
    ulong source = ulong(gid.y) * headCount * headDimension + i;
    keys[slot] = key[source];
    values[slot] = value[source];
}

// MARK: Attention

// `attention_decode`, one threadgroup per (query head, item): the item's `position + 1` visible positions of its own slot, with
// the scores in host-sized threadgroup memory (`maxVisible` of the batch, four bytes each). The three steps, the 128 threads and the
// order of every sum are the single-token kernel's. There is no mask: an item sees positions up to its own, and a later token of
// the same prefill chunk is in the cache but beyond `visible`. Like the single-token kernel it has no bounds guard; the host
// refuses a batch whose positions do not fit. Grid: (queryHeadCount, batch) threadgroups.
kernel void attention_batch(device const float *query         [[buffer(0)]],
                            device const float *keys          [[buffer(1)]],
                            device const float *values        [[buffer(2)]],
                            device float *out                 [[buffer(3)]],
                            device const BatchItem *items     [[buffer(4)]],
                            constant uint &headDimension      [[buffer(5)]],
                            constant uint &queryHeadCount     [[buffer(6)]],
                            constant uint &queriesPerKVHead   [[buffer(7)]],
                            constant uint &layer              [[buffer(8)]],
                            constant float &scale             [[buffer(9)]],
                            constant ulong &slotStride        [[buffer(10)]],
                            constant ulong &layerStride       [[buffer(11)]],
                            constant uint &headStride         [[buffer(12)]],
                            constant uint &positionStride     [[buffer(13)]],
                            threadgroup float *scores         [[threadgroup(0)]],
                            uint2 groupID   [[threadgroup_position_in_grid]],
                            uint2 threadID  [[thread_position_in_threadgroup]],
                            uint2 groupSize [[threads_per_threadgroup]],
                            uint lane       [[thread_index_in_simdgroup]],
                            uint simdIndex  [[simdgroup_index_in_threadgroup]],
                            uint simdCount  [[simdgroups_per_threadgroup]]) {
    threadgroup float scratch[32];

    // Metal wants the three grid attributes to have the same shape, so they are all two-dimensional here; the groups are
    // one-dimensional and only `.x` is used.
    uint tid = threadID.x;
    uint threads = groupSize.x;
    uint head = groupID.x;
    BatchItem item = items[groupID.y];
    uint visible = item.position + 1;
    uint kvHead = head / queriesPerKVHead;
    ulong base = ulong(item.slot) * slotStride + ulong(layer) * layerStride + ulong(kvHead) * headStride;
    ulong row = ulong(groupID.y) * queryHeadCount + head;
    device const float *q = query + row * headDimension;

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
        out[row * headDimension + d] = total / sum;
    }
}

// MARK: Choosing rows

// `out[r] = source[rows[r]]`: the rows of a batch that asked for logits, packed together, so that the final norm and the output
// matrix (the biggest of a small model) run for those rows alone. Grid: (width, count).
kernel void gather_rows(device const float *source [[buffer(0)]],
                        device float *out          [[buffer(1)]],
                        device const uint *rows    [[buffer(2)]],
                        constant uint &width       [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= width) return;
    out[ulong(gid.y) * width + i] = source[ulong(rows[gid.y]) * width + i];
}

// MARK: Mixture of experts

// `moe_router_topk`, one threadgroup of one thread per item: the item's softmax over `expertCount` experts and its `usedCount`
// rounds of arg-max, ties to the lower id, exactly as the single-token kernel. `ids` and `weights` hold `usedCount` entries per
// item. Grid: `batch` threadgroups of one thread each.
kernel void moe_router_topk_batch(device const float *logits       [[buffer(0)]],
                                  device uint *ids                 [[buffer(1)]],
                                  device float *weights            [[buffer(2)]],
                                  constant uint &expertCount       [[buffer(3)]],
                                  constant uint &usedCount         [[buffer(4)]],
                                  constant uint &renormalize       [[buffer(5)]],
                                  constant float &scale            [[buffer(6)]],
                                  threadgroup float *probabilities [[threadgroup(0)]],
                                  uint item [[threadgroup_position_in_grid]],
                                  uint tid  [[thread_position_in_threadgroup]]) {
    if (tid != 0) return;
    device const float *itemLogits = logits + ulong(item) * expertCount;
    device uint *itemIDs = ids + ulong(item) * usedCount;
    device float *itemWeights = weights + ulong(item) * usedCount;
    float largest = -INFINITY;
    for (uint e = 0; e < expertCount; ++e) largest = max(largest, itemLogits[e]);
    float total = 0.0f;
    for (uint e = 0; e < expertCount; ++e) {
        probabilities[e] = exp(itemLogits[e] - largest);
        total += probabilities[e];
    }
    for (uint e = 0; e < expertCount; ++e) probabilities[e] /= total;

    for (uint k = 0; k < usedCount; ++k) {
        uint best = 0;
        float bestProbability = -1.0f;
        for (uint e = 0; e < expertCount; ++e) {
            if (probabilities[e] > bestProbability) {
                bestProbability = probabilities[e];
                best = e;
            }
        }
        itemIDs[k] = best;
        itemWeights[k] = bestProbability;
        probabilities[best] = -1.0f;
    }
    if (renormalize != 0) {
        float selected = 0.0f;
        for (uint k = 0; k < usedCount; ++k) selected += itemWeights[k];
        float divisor = max(selected, 6.103515625e-5f);
        for (uint k = 0; k < usedCount; ++k) itemWeights[k] /= divisor;
    }
    if (scale != 0.0f && scale != 1.0f) {
        for (uint k = 0; k < usedCount; ++k) itemWeights[k] *= scale;
    }
}

// `moe_combine`: `out[b] = Σ_k weights[b][k] · expertOutputs[b][k]`, the sum over k in the single-token kernel's order.
// `expertOutputs` holds `usedCount` rows of `count` features per item. Grid: (count, batch).
kernel void moe_combine_batch(device const float *expertOutputs [[buffer(0)]],
                              device const float *weights       [[buffer(1)]],
                              device float *out                 [[buffer(2)]],
                              constant uint &count              [[buffer(3)]],
                              constant uint &usedCount          [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    if (i >= count) return;
    device const float *outputs = expertOutputs + ulong(gid.y) * usedCount * count;
    device const float *itemWeights = weights + ulong(gid.y) * usedCount;
    float total = 0.0f;
    for (uint k = 0; k < usedCount; ++k) total += itemWeights[k] * outputs[k * count + i];
    out[ulong(gid.y) * count + i] = total;
}
