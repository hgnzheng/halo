// Each block owns complete tiles. No atomics or dependency on block arrival order.
#ifdef __CUDACC__
// Only grid synchronization is needed. Skip parsing libcu++ atomics in NVRTC.
#define _CG_LIMIT_INCLUDED_DEPENDENCIES
#include <cooperative_groups.h>
#define ADAM_INLINE __device__ __forceinline__
#else
// The CPU tests compile the same element math and descriptor lookup with a host compiler.
#include <math.h>
#include <string.h>
#define ADAM_INLINE inline
#endif

namespace clipped_adam {
using Index = unsigned long long;
using Word = unsigned int;
constexpr int Threads = 256;
constexpr int Tile = 4 * Threads;

struct Row {
    Index p, g, m, v, length, first, flags, seed;
};
static_assert(sizeof(Row) == 8 * sizeof(Index));
struct Hyper {
    float b1, b2, c1, c2, rate, sqrt_bc2, epsilon, decay;
};

ADAM_INLINE const Row& locate(const Row* rows, int count, Index tile) {
    int left = 0, right = count;
    while (right - left > 1) {
        int mid = left + (right - left) / 2;
        if (rows[mid].first <= tile) left = mid;
        else right = mid;
    }
    return rows[left];
}

ADAM_INLINE Word bits(float x) {
#ifdef __CUDACC__
    return __float_as_uint(x);
#else
    Word u;
    memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

ADAM_INLINE float as_float(Word u) {
#ifdef __CUDACC__
    return __uint_as_float(u);
#else
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

ADAM_INLINE Word high_product(Word a, Word b) {
#ifdef __CUDACC__
    return __umulhi(a, b);
#else
    return (Index(a) * b) >> 32;
#endif
}

// Philox4x32-10. One counter per four consecutive elements, local to each parameter.
ADAM_INLINE void draw(Word seed, Index counter, Word (&noise)[4]) {
    Word a = counter, b = counter >> 32, c = 0, d = 0, k0 = seed, k1 = 0;
    constexpr Word m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
    for (int i = 0; i < 10; ++i) {
        Word next_a = high_product(c, m1) ^ b ^ k0;
        Word next_c = high_product(a, m0) ^ d ^ k1;
        b = m1 * c;
        d = m0 * a;
        a = next_a;
        c = next_c;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    // The two nested tl.join calls in the Triton optimizer interleave the two pairs.
    noise[0] = a;
    noise[1] = c;
    noise[2] = b;
    noise[3] = d;
}

ADAM_INLINE Word nearest(float x) {
    Word u = bits(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

ADAM_INLINE float read_value(Index ptr, Index i, bool bf16) {
    if (bf16) return as_float(Word(reinterpret_cast<const unsigned short*>(ptr)[i]) << 16);
    return reinterpret_cast<const float*>(ptr)[i];
}

ADAM_INLINE float squares(const Row* rows, int count, Index tiles, int block, int blocks, int thread) {
    float sum = 0.f;
    for (Index tile = block; tile < tiles; tile += blocks) {
        const Row& r = locate(rows, count, tile);
        Index first = (tile - r.first) * Tile;
        for (int j = 0; j < Tile; j += Threads) {
            Index i = first + j + thread;
            if (i < r.length) {
                float g = read_value(r.g, i, r.flags & 2);
                sum = fmaf(g, g, sum);
            }
        }
    }
    return sum;
}

ADAM_INLINE bool apply_step(float norm, const bool* skip) {
    return isfinite(norm) && !(skip && *skip);
}

ADAM_INLINE float clip(float norm, float limit) {
    return limit > 0.f ? fminf(1.f, limit / (norm + 1.e-6f)) : 1.f;
}

ADAM_INLINE void update(const Row& r, Index start, float scale, Hyper h) {
    const bool bf16 = r.flags & 1, bf16_grad = r.flags & 2;
    Word noise[4];
    if (bf16) draw(r.seed, start / 4, noise);
    if (bf16_grad) scale = as_float(nearest(scale) << 16);
    for (int j = 0; j < 4; ++j) {
        Index i = start + j;
        if (i >= r.length) break;
        float grad = read_value(r.g, i, bf16_grad) * scale;
        if (bf16_grad) grad = as_float(nearest(grad) << 16);
        float m = fmaf(h.c1, grad, h.b1 * read_value(r.m, i, bf16));
        float v = fmaf(h.c2 * grad, grad, h.b2 * read_value(r.v, i, bf16));
        float param = read_value(r.p, i, bf16);
        if (r.flags & 4) param *= h.decay;
        param -= (h.rate * m) / (sqrtf(v) / h.sqrt_bc2 + h.epsilon);
        if (bf16) {
            reinterpret_cast<unsigned short*>(r.m)[i] = nearest(m);
            reinterpret_cast<unsigned short*>(r.v)[i] = (bits(v) + (noise[j] >> 16)) >> 16;
            reinterpret_cast<unsigned short*>(r.p)[i] = (bits(param) + (noise[j] & 0xffffu)) >> 16;
        } else {
            reinterpret_cast<float*>(r.m)[i] = m;
            reinterpret_cast<float*>(r.v)[i] = v;
            reinterpret_cast<float*>(r.p)[i] = param;
        }
    }
}

#ifdef __CUDACC__
ADAM_INLINE float warp_sum(float x) {
    for (int delta = 16; delta > 0; delta >>= 1)
        x += __shfl_down_sync(0xffffffff, x, delta);
    return x;
}

// Only thread zero consumes the result.
ADAM_INLINE float block_sum(float x) {
    __shared__ float sums[Threads / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (!lane) sums[warp] = x;
    __syncthreads();
    return !warp ? warp_sum(lane < Threads / 32 ? sums[lane] : 0.f) : 0.f;
}

extern "C" __global__ void clip_adamw(
    const Row* rows, int count, Index tiles, float* partial, float* result,
    const float* global_norm, const bool* skip, float limit, float b1, float b2,
    float c1, float c2, float rate, float sqrt_bc2, float epsilon, float decay,
    const float* deferred, float expert_scale, int mode
) {
    __shared__ float norm;
    // Mode 0 updates the complete set, 1 consumes the reduced scale, 2 returns one local bucket.
    if (mode == 1) {
        if (!threadIdx.x) norm = 0.f;
    } else if (global_norm) {
        if (!threadIdx.x) norm = *global_norm;
    } else {
        float sum = block_sum(squares(rows, count, tiles, blockIdx.x, gridDim.x, threadIdx.x));
        if (!threadIdx.x) partial[blockIdx.x] = sum;
        cooperative_groups::this_grid().sync();
        // Replicate this small, fixed-order reduction to avoid a second grid barrier.
        sum = 0.f;
        for (unsigned i = threadIdx.x; i < gridDim.x; i += Threads) sum += partial[i];
        sum = block_sum(sum);
        if (mode == 2) {
            if (!blockIdx.x && !threadIdx.x) *result = sum;
            return;
        }
        if (!threadIdx.x) norm = sqrtf(sum);
    }
    __syncthreads();
    if (!blockIdx.x && !threadIdx.x) *result = norm;
    if (!apply_step(norm, skip)) return;
    float scale = deferred ? *deferred : clip(norm, limit);
    for (Index tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const Row& r = locate(rows, count, tile);
        update(r, (tile - r.first) * Tile + 4 * threadIdx.x, (r.flags & 8) ? scale*expert_scale : scale,
               {b1, b2, c1, c2, rate, sqrt_bc2, epsilon, decay});
    }
}
#endif
}  // namespace clipped_adam
#undef ADAM_INLINE
