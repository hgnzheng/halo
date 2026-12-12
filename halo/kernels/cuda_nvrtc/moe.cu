// A warp ranks 128 FP32 sigmoid scores. Keep PyTorch's sigmoid to avoid changing near ties.
#ifdef __CUDACC__
#define _CG_LIMIT_INCLUDED_DEPENDENCIES
#include <cooperative_groups.h>
#define INLINE __device__ __forceinline__
constexpr int lanes = 32;
#else
#include <cmath>
#include <cstring>
#define INLINE inline
constexpr int lanes = 1;
#endif
using I = long long;
using BF = unsigned short;
constexpr unsigned warp_mask = ~0u;
constexpr int invalid = (-2147483647 - 1);

INLINE int key(float x) {
    int u;
#ifdef __CUDACC__
    u = __float_as_int(x);
#else
    memcpy(&u, &x, 4);
#endif
    return x != x ? 2147483647 : u < 0 ? u ^ 0x7fffffff : u;
}

INLINE int maximum(int v) {
#ifdef __CUDACC__
    return __reduce_max_sync(warp_mask, v);
#else
    return v;
#endif
}

INLINE int first(int v) {
#ifdef __CUDACC__
    return __reduce_min_sync(warp_mask, v);
#else
    return v;
#endif
}

// Unsorted CUDA topk emits the strict winners in input order, then ties in input order.
INLINE void top6(const float* scores, const float* bias, I* ids, float* selected, int lane) {
    constexpr int n = 128 / lanes;
    int keys[n], winner[6], rank[6];
    #pragma unroll
    for (int j = 0; j < n; ++j) {
        int e = lane + j * lanes;
        keys[j] = key(scores[e] + bias[e]);
    }
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        int best = invalid, idx = 128;
        #pragma unroll
        for (int j = 0; j < n; ++j)
            if (keys[j] > best) { best = keys[j]; idx = lane + j * lanes; }
        rank[r] = maximum(best);
        winner[r] = first(best == rank[r] ? idx : 128);
        #pragma unroll
        for (int j = 0; j < n; ++j)
            if (lane + j * lanes == winner[r]) keys[j] = invalid;
    }
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        if (r % lanes == lane) {
            int dest = 0;
            #pragma unroll
            for (int s = 0; s < 6; ++s)
                dest += (winner[s] < winner[r] && rank[s] > rank[5]) ||
                        (rank[r] == rank[5] && (rank[s] > rank[5] || winner[s] < winner[r]));
            ids[dest] = winner[r];
            selected[dest] = scores[winner[r]];
        }
    }
}

INLINE float activation(float x) { return x <= 0 ? 0 : x*x; }
INLINE float adjoint(float x, float dy) { return x <= 0 ? 0 : dy*(2*x); }

#ifdef __CUDACC__
INLINE float read(BF x) { return __uint_as_float(unsigned(x) << 16); }
INLINE BF pack(float x) {
    BF y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

extern "C" __global__ void select_top6(const float* scores, const float* bias, I* ids, float* gates, int rows) {
    I row = (I(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row < rows) top6(scores + row*128, bias, ids + row*6, gates + row*6, threadIdx.x % 32);
}

// One resident grid, 256 threads per block. Each block owns a contiguous slice of the input.
// The histogram, exclusive scan and stable scatter stay on device, including the per-token inverse.
extern "C" __global__ void route(const float* scores, const float* bias, I* ids, float* gates,
    const BF* x, BF* sorted, int* hist, int* offsets, int* inverse, int* slots,
    int rows, int k, int experts, int width, int pitch, int live, I* tokens, I* groups) {
    __shared__ int count[256], per_warp[8][256], sums[8];
    const int t = threadIdx.x, w = t / 32, lane = t % 32, b = blockIdx.x;
    int start = I(rows)*b/gridDim.x, end = I(rows)*(b+1)/gridDim.x;
    count[t] = 0;
    __syncthreads();
    if (scores) {
        for (int r = start + w; r < end; r += 8) {
            top6(scores + I(r)*128, bias, ids + r*6, gates + r*6, lane);
            __syncwarp();
            if (lane < 6) atomicAdd(&count[ids[r*6 + lane]], 1);
        }
    } else {
        for (int i = start*k+t; i < end*k; i += 256) {
            I e = ids[i];
            if (e >= 0 && e < experts) atomicAdd(&count[e], 1);
        }
    }
    __syncthreads();
    if (t < experts) hist[b*256+t] = count[t];
    cooperative_groups::this_grid().sync();

    // Coalesced across experts. Each block also needs the number of its own predecessors.
    int total = 0, prior = 0;
    if (t < experts) {
        for (int j = 0; j < gridDim.x; ++j) {
            int n = hist[j*256+t];
            if (j < b) prior += n;
            total += n;
        }
    }
    // Scan expert counts within each warp, then add the preceding warps' totals.
    int prefix = total;
    #pragma unroll
    for (int d=1; d<32; d<<=1) {
        int left = __shfl_up_sync(warp_mask, prefix, d);
        if (lane >= d) prefix += left;
    }
    if (lane == 31) sums[w] = prefix;
    __syncthreads();
    prefix += __reduce_add_sync(warp_mask, lane < w ? sums[lane] : 0);
    count[t] = prefix - total + prior;
    if (b == 0) {
        // DeepEP needs cumulative ends and the allocation check. Local offsets end with the total.
        if (t < experts) offsets[t] = tokens ? prefix : prefix - total;
        if (t == 255) offsets[experts] = tokens ? int(prefix == live) : prefix;
    }
    // Warp votes rank equal IDs in lane order. Prefix across warps preserves input order.
    for (int base = start*k; base < end*k; base += 256) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) per_warp[j][t] = 0;
        __syncthreads();
        int i = base+t;
        I id = i < end*k ? ids[i] : -1;
        int e = id >= 0 && id < experts ? int(id) : -1;
        unsigned peers = __match_any_sync(warp_mask, e);
        int local = __popc(peers & ((1u << lane)-1));
        if (e >= 0 && local == 0) per_warp[w][e] = __popc(peers);
        __syncthreads();
        int pos = count[t];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int n = per_warp[j][t];
            per_warp[j][t] = pos;
            pos += n;
        }
        count[t] = pos;
        __syncthreads();
        if (e >= 0) {
            int dest = per_warp[w][e] + local;
            inverse[i] = dest;
            // The caller also checks the total asynchronously before GEMM.
            if (dest < live) {
                slots[dest] = i;
                if (tokens) {
                    tokens[dest] = i/k;
                    groups[dest] = e;
                }
            }
        } else if (i < end*k) inverse[i] = live;
        __syncthreads();
    }
    // Each block reads only its own inverse entries.
    for (int i = start*k+w; i < end*k; i += 8) {
        I dst = inverse[i];
        if (dst < live)
            for (int c = lane; c < width; c += 32)
                sorted[dst*width+c] = x[I(i/k)*pitch+c];
    }
    // DeepEP combines local assignments in sorted expert order, skipping sentinel entries.
    if (tokens) {
        __syncthreads();
        for (int r=start+t; r<end; r+=256) {
            int values[6];
            #pragma unroll
            for (int i=0;i<6;++i) {
                int v=inverse[r*6+i];
                #pragma unroll
                for (int j=0;j<i;++j) {
                    int old=values[j];
                    values[j]=min(v,old);
                    v=max(v,old);
                }
                values[i]=v;
            }
            #pragma unroll
            for (int i=0;i<6;++i) inverse[r*6+i]=values[i];
        }
    }
}

extern "C" __global__ void relu2(const BF* x, const BF* dy, BF* y, BF* dx, int rows, int width,
                                  int sx, int sd) {
    I i = I(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= I(rows)*width) return;
    I r = i / width, c = i % width;
    float v = read(x[r*sx+c]);
    if (y) y[i] = pack(activation(v));
    if (dx) dx[i] = pack(adjoint(v, read(dy[r*sd+c])));
}

extern "C" __global__ void combine(const BF* y, const BF* gates, const void* inv, BF* out,
                                   int n, int rows, int k, int width, int wide) {
    I i = I(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= I(rows)*width) return;
    I r = i / width, c = i % width;
    float v = 0;
    for (int j = 0; j < k; ++j) {
        I p = r*k+j;
        I s = wide ? ((const I*)inv)[p] : ((const int*)inv)[p];
        if (s >= 0 && s < n) v += read(y[s*width+c]) * (gates ? read(gates[s]) : 1.f);
    }
    out[i] = pack(v);
}

extern "C" __global__ void scatter_grad(const BF* grad, const BF* y, const BF* gates,
    const I* rows, const int* slots, BF* de, float* dw, int nslots, int nrows, int stride, int width) {
    __shared__ float partial[8];
    I i = blockIdx.x, row = rows[i];
    int t = threadIdx.x, slot = slots[i];
    bool live = slot >= 0 && slot < nslots && row >= 0 && row < nrows;
    float acc = 0;
    for (int c = t; c < width; c += 256) {
        float g = live ? read(grad[row*stride+c]) : 0.f;
        de[i*width+c] = live ? pack(g*read(gates[i])) : 0;
        if (live) acc += g*read(y[i*width+c]);
    }
    for (int s = 16; s; s >>= 1) acc += __shfl_down_sync(warp_mask, acc, s);
    if (!(t % 32)) partial[t/32] = acc;
    __syncthreads();
    if (t < 32) {
        acc = t < 8 ? partial[t] : 0;
        for (int s = 4; s; s >>= 1) acc += __shfl_down_sync(warp_mask, acc, s);
        if (!t && live) dw[slot] = read(pack(acc));
    }
}
#endif
