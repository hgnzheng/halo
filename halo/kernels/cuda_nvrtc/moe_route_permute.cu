// Each block covers eight complete warps of slots. Count ids in the supplied expert range.
extern "C" __global__ void histogram(const i64* ids, int* hist, int n, int experts) {
    __shared__ int bins[256];
    int t = threadIdx.x, i = blockIdx.x * 256 + t;
    if (t < experts) bins[t] = 0;
    __syncthreads();
    i64 id = i < n ? ids[i] : -1;
    if (id >= 0 && id < experts) atomicAdd(bins + id, 1);
    __syncthreads();
    if (t < experts) hist[t * gridDim.x + blockIdx.x] = bins[t];
}

// One warp per global expert. Sum the block counts before adding to the FP32 counter.
extern "C" __global__ void add_load(const int* hist, float* counter, int blocks, int experts, int fresh) {
    int e = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (e >= experts) return;
    int count = 0;
    for (int j = lane; j < blocks; j += 32) count += hist[e * blocks + j];
    #pragma unroll
    for (int d = 16; d; d >>= 1) count += __shfl_down_sync(0xffffffff, count, d);
    if (!lane) counter[e] = (fresh ? 0.f : counter[e]) + float(count);
}

__device__ __forceinline__ int inclusive(int x) {
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xffffffff, x, d);
        if ((threadIdx.x & 31) >= d) x += v;
    }
    return x;
}

// One warp per expert. Replace counts by exclusive block offsets within the expert.
extern "C" __global__ void scan(int* hist, int* ends, int* ok, int blocks, int experts, int valid) {
    __shared__ int totals[32];
    int t = threadIdx.x, lane = t & 31;
    for (int e = t >> 5; e < experts; e += 8) {
        int carry = 0;
        for (int start = 0; start < blocks; start += 32) {
            int b = start + lane;
            int count = b < blocks ? hist[e * blocks + b] : 0;
            int end = inclusive(count);
            if (b < blocks) hist[e * blocks + b] = carry + end - count;
            carry += __shfl_sync(0xffffffff, end, 31);
        }
        if (!lane) totals[e] = carry;
    }
    __syncthreads();
    if (t < 32) {
        int end = inclusive(t < experts ? totals[t] : 0);
        if (t < experts) ends[t] = end;
        if (t == 31) *ok = end == valid;
    }
}

extern "C" __global__ void place(const i64* ids, const int* hist, const int* ends, const int* ok,
                                 int* dest, i64* tokens, int* slots, i64* sorted, i64* inverse,
                                 int n, int experts, int valid, int k) {
    if (!*ok) return;
    __shared__ int counts[8][32];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5, i = blockIdx.x * 256 + t;
    i64 id = i < n ? ids[i] : -1;
    int e = id >= 0 && id < experts ? int(id) : -1;
    counts[warp][lane] = 0;
    unsigned peers = __match_any_sync(0xffffffff, e);
    int rank = __popc(peers & ((1u << lane) - 1));
    __syncwarp();
    if (e >= 0 && !rank) counts[warp][e] = __popc(peers);
    __syncthreads();
    int pos = valid;
    if (e >= 0) {
        pos = (e ? ends[e-1] : 0) + hist[e * gridDim.x + blockIdx.x] + rank;
        for (int w = 0; w < warp; ++w) pos += counts[w][e];
        tokens[pos] = i / k;
        slots[pos] = i;
        sorted[pos] = e;
    }
    // Rank the k positions, including equal sentinels, in expert order.
    int index = 0, first = lane & -k;
    for (int a = 0; a < k; ++a) {
        int j = first + a;
        int other = __shfl_sync(0xffffffff, pos, j);
        index += other < pos || (other == pos && j < lane);
    }
    if (i < n) {
        dest[i] = pos;
        inverse[(i & -k) + index] = pos;
    }
}

extern "C" __global__ void gather(const float4* x, const i64* tokens, float4* y, int width,
                                  const float* weights, const int* slots, bf* routed) {
    i64 j = blockIdx.x, row = tokens[j];
    if (weights && !threadIdx.x) routed[j] = rn(weights[slots[j]]);
    for (int h = threadIdx.x; h < width; h += blockDim.x) y[j*width+h] = x[row*width+h];
}

extern "C" __global__ void combine(const float4* x, const i64* inverse, const bf* weights,
                                   float4* y, int width, int rows, int k) {
    i64 row = blockIdx.x;
    for (int h = threadIdx.x; h < width; h += blockDim.x) {
        float sum[8] = {};
        for (int a = 0; a < k; ++a) {
            i64 j = inverse[row*k+a];
            if (j < 0 || j >= rows) continue;
            Vec v = {x[j*width+h]};
            float w = weights ? fp(weights[j]) : 1.f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) sum[b] += w * fp(v.lane[b]);
        }
        Vec out;
        #pragma unroll
        for (int b = 0; b < 8; ++b) out.lane[b] = rn(sum[b]);
        y[row*width+h] = out.raw;
    }
}

extern "C" __global__ void combine_grad(const float4* dy, const float4* x, const bf* weights,
                                        const i64* tokens, float4* dx, float* dw, int width) {
    i64 j = blockIdx.x, row = tokens[j];
    // Keep the 128-thread, eight-accumulator reduction order of the grouped expert path.
    float dots[8] = {}, w = fp(weights[j]);
    for (int h = threadIdx.x; h < width; h += blockDim.x) {
        Vec v = {dy[row*width+h]}, grad, value;
        if (x) value.raw = x[j*width+h];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            float g = fp(v.lane[b]);
            grad.lane[b] = rn(g * w);
            if (x) dots[b] = fmaf(g, fp(value.lane[b]), dots[b]);
        }
        dx[j*width+h] = grad.raw;
    }
    if (x) {
        float dot = dots[0];
        #pragma unroll
        for (int b = 1; b < 8; ++b) dot += dots[b];
        dot = block_sum(dot);
        if (!threadIdx.x) dw[j] = dot;
    }
}
