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

// One aligned 128-bit transaction. Check the actual rows, including storage offsets and pitch.
union BF8 {
    uint4 bits;
    BF v[8];
};

INLINE bool aligned(const BF* p) { return (reinterpret_cast<I>(p) & 15) == 0; }

INLINE BF8 load8(const BF* p) {
    BF8 a;
    uint4& b = a.bits;
    asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(__cvta_generic_to_global(p)) : "memory");
    return a;
}

INLINE void store8(BF* p, BF8 v) {
    uint4 b = v.bits;
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(__cvta_generic_to_global(p)), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w) : "memory");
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
    // Assign the remainder to the first blocks. The product stays within the row count.
    int blocks = gridDim.x, chunk = rows / blocks, extra = rows % blocks;
    int start = b*chunk + min(b, extra), end = start + chunk + (b < extra);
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
        if (dst >= live) continue;
        const BF* src = x + I(i/k)*pitch;
        BF* out = sorted + dst*width;
        int stop = aligned(src) && aligned(out) ? width & ~7 : 0;
        #pragma unroll 2
        for (unsigned c = lane*8; c < stop; c += 32*8) store8(out+c, load8(src+c));
        #pragma unroll 2
        for (unsigned c = unsigned(stop)+lane; c < width; c += 32) out[c] = src[c];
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
    I r = blockIdx.x;
    if (r >= rows) return;
    x += r*sx;
    if (y) y += r*width;
    if (dx) {
        dy += r*sd;
        dx += r*width;
    }
    int stop = aligned(x) && aligned(y) && aligned(dx) && aligned(dy) ? width & ~7 : 0;
    for (unsigned c = threadIdx.x*8; c < stop; c += blockDim.x*8) {
        BF8 a = load8(x+c), g, value, grad;
        if (dx) g = load8(dy+c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = read(a.v[j]);
            if (y) value.v[j] = pack(activation(v));
            if (dx) grad.v[j] = pack(adjoint(v, read(g.v[j])));
        }
        if (y) store8(y+c, value);
        if (dx) store8(dx+c, grad);
    }
    for (unsigned c = stop+threadIdx.x; c < width; c += blockDim.x) {
        float v = read(x[c]);
        if (y) y[c] = pack(activation(v));
        if (dx) dx[c] = pack(adjoint(v, read(dy[c])));
    }
}

struct Source {
    const BF* row;
    float gate;
};

INLINE Source source(const BF* y, const BF* gates, const void* inv, I p, int wide, int n, int width) {
    I s = wide ? ((const I*)inv)[p] : ((const int*)inv)[p];
    if (s < 0 || s >= n) return {nullptr, 0.f};
    return {y + s*width, gates ? read(gates[s]) : 1.f};
}

extern "C" __global__ void combine(const BF* y, const BF* gates, const void* inv, BF* out,
                                   int n, int rows, int k, int width, int wide) {
    I r = blockIdx.x;
    if (r >= rows) return;
    out += r*width;
    // Share the row map and gate loads across column groups. Longer maps use the scalar loop.
    __shared__ Source sources[256];
    int t = threadIdx.x;
    bool ready = k <= 256 && aligned(out);
    if (t < k && t < 256) {
        Source src = source(y, gates, inv, r*k+t, wide, n, width);
        sources[t] = src;
        ready &= aligned(src.row);
    }
    int stop = __syncthreads_and(ready) ? width & ~7 : 0;
    for (unsigned c = t*8; c < stop; c += blockDim.x*8) {
        float sum[8] = {};
        for (int j = 0; j < k; ++j) {
            Source src = sources[j];
            if (!src.row) continue;
            BF8 a = load8(src.row+c);
            #pragma unroll
            for (int l = 0; l < 8; ++l) sum[l] += read(a.v[l])*src.gate;
        }
        BF8 result;
        #pragma unroll
        for (int l = 0; l < 8; ++l) result.v[l] = pack(sum[l]);
        store8(out+c, result);
    }
    for (unsigned c = unsigned(stop)+t; c < width; c += blockDim.x) {
        float v = 0;
        for (int j = 0; j < k; ++j) {
            Source src = j < 256 ? sources[j] : source(y, gates, inv, r*k+j, wide, n, width);
            if (src.row) v += read(src.row[c])*src.gate;
        }
        out[c] = pack(v);
    }
}

extern "C" __global__ void scatter_grad(const BF* grad, const BF* y, const BF* gates,
    const I* rows, const int* slots, BF* de, float* dw, int nslots, int nrows, int stride, int width, int n) {
    // Each lane owns eight adjacent columns of the original 256-thread reduction.
    I i = I(blockIdx.x)*(blockDim.x/32) + threadIdx.x/32;
    if (i >= n) return;
    int lane = threadIdx.x % 32, slot = slots[i];
    I row = rows[i];
    bool live = slot >= 0 && slot < nslots && row >= 0 && row < nrows;
    if (live) grad += row*stride;
    y += i*width;
    de += i*width;
    float gate = live ? read(gates[i]) : 0.f;
    float acc[8] = {};
    int stop = aligned(grad) && aligned(y) && aligned(de) ? width & ~7 : 0;
    unsigned c = lane*8;
    for (; c < stop; c += 256) {
        BF8 g, a, result = {};
        if (live) {
            g = load8(grad+c);
            a = load8(y+c);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = read(g.v[j]);
                result.v[j] = pack(v*gate);
                acc[j] += v*read(a.v[j]);
            }
        }
        store8(de+c, result);
    }
    for (; c < width; c += 256) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (c+j >= width) break;
            float g = live ? read(grad[c+j]) : 0.f;
            de[c+j] = live ? pack(g*gate) : 0;
            if (live) acc[j] += g*read(y[c+j]);
        }
    }
    if (!live) return;
    // Preserve the FP32 tree: column distances 16,8 across lanes, 4,2,1 within a lane,
    // then 128,64,32 across the eight former warp sums.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] += __shfl_down_sync(warp_mask, acc[j], 2);
        acc[j] += __shfl_down_sync(warp_mask, acc[j], 1);
    }
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
        #pragma unroll
        for (int j = 0; j < d; ++j) acc[j] += acc[j+d];
    }
    float sum = acc[0];
    for (int d = 16; d >= 4; d >>= 1) sum += __shfl_down_sync(warp_mask, sum, d);
    if (!lane) dw[slot] = read(pack(sum));
}
#endif
