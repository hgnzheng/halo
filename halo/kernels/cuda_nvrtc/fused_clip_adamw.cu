// The host fills one 64-byte descriptor per local shard and appends a zero counter.
struct TensorDesc {
    void *p, *g, *m, *v;
    u64 n, start, hash;
    int group, flags;  // bit 0: FP32 gradient, bit 1: FP32 state, bit 2: expert
};
static_assert(sizeof(TensorDesc) == 64);

struct Factors {
    float b1, b2, step, correction, eps, decay, a1, a2;
};

__device__ __forceinline__ u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Same counter and lane order as randint4x followed by two nested joins.
__device__ __forceinline__ uint4 noise(unsigned seed, unsigned lane) {
    unsigned key = 0;
    uint4 v = {lane, 0, 0, 0};
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        v = {__umulhi(0xcd9e8d57u, v.z) ^ v.y ^ seed, 0xcd9e8d57u*v.z,
             __umulhi(0xd2511f53u, v.x) ^ v.w ^ key, 0xd2511f53u*v.x};
        seed += 0x9e3779b9u;
        key += 0xbb67ae85u;
    }
    return {v.x, v.z, v.y, v.w};
}

union Quad {
    float4 f;
    uint2 b;
    bf halfs[4];
    float values[4];
};
__device__ __forceinline__ Quad read4(const void* p, u64 i, bool full, u64 n) {
    Quad x = {};
    if (i*4+4 > n) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            u64 at = 4*i+j;
            if (full) x.values[j] = at < n ? ((const float*)p)[at] : 0.f;
            else x.halfs[j] = at < n ? ((const bf*)p)[at] : 0;
        }
    } else if (full) x.f = ((const float4*)p)[i];
    else x.b = ((const uint2*)p)[i];
    return x;
}

__device__ __forceinline__ float value(Quad x, int j, bool full) {
    return full ? x.values[j] : fp(x.halfs[j]);
}

__device__ __forceinline__ void write4(void* p, u64 i, Quad x, bool full, u64 n) {
    if (i*4+4 > n) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            u64 at = 4*i+j;
            if (at < n) {
                if (full) ((float*)p)[at] = x.values[j];
                else ((bf*)p)[at] = x.halfs[j];
            }
        }
    } else if (full) ((float4*)p)[i] = x.f;
    else ((uint2*)p)[i] = x.b;
}

// Blocks walk increasing tile numbers so a single cursor serves every shard.
extern "C" __global__ void norm_buckets(TensorDesc* table, int count, u64 tiles, int buckets,
                                       volatile float* partial, float* out) {
    float total[5] = {};
    int slot = 0;
    for (u64 tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        while (slot+1 < count && table[slot+1].start <= tile) ++slot;
        TensorDesc d = table[slot];
        u64 i = (tile - d.start)*256 + threadIdx.x;
        if (i*4 < d.n) {
            Quad g = read4(d.g, i, d.flags & 1, d.n);
            float s = 0.f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float a = value(g, b, d.flags & 1);
                s += a*a;
            }
            #pragma unroll
            for (int j = 0; j < 5; ++j) if (d.group == j) total[j] += s;
        }
    }
    #pragma unroll
    for (int b = 0; b < 5; ++b) if (b < buckets) {
        float s = block_sum(total[b]);
        if (!threadIdx.x) partial[b*gridDim.x + blockIdx.x] = s;
    }
    // Last-block retirement avoids a grid barrier. Only thread zero publishes partials.
    __shared__ int last;
    if (!threadIdx.x) {
        __threadfence();
        last = atomicInc((unsigned*)(table+count), gridDim.x-1) == gridDim.x-1;
    }
    __syncthreads();
    if (last) {
        for (int b = 0; b < buckets; ++b) {
            float s = 0.f;
            for (unsigned j = threadIdx.x; j < gridDim.x; j += 256) s += partial[b*gridDim.x+j];
            s = block_sum(s);
            if (!threadIdx.x) out[b] = s;
        }
    }
}

extern "C" __global__ void clip_adamw(const TensorDesc* table, int count, u64 tiles, const Factors* factors,
                                      int groups, const i64* applied, u64 step, u64 key, const float* norm,
                                      float limit, float expert_scale, const bool* skip) {
#ifdef STANDARD_ADAMW
    constexpr bool torch_math = true;
#else
    constexpr bool torch_math = false;
#endif
    if (skip && *skip) return;
    i64 adjust = applied ? *applied : 0;
    float scale = norm ? (limit > 0.f ? fminf(1.f, limit/(*norm + 1.e-6f)) : *norm) : 1.f;
    u64 base = mix(key ^ (step + adjust));
    int slot = 0;
    for (u64 tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        while (slot+1 < count && table[slot+1].start <= tile) ++slot;
        TensorDesc d = table[slot];
        u64 i = (tile - d.start)*256 + threadIdx.x;
        if (i*4 >= d.n) continue;
        Factors h = factors[adjust*groups+d.group];
        bool full = d.flags & 2, grad32 = d.flags & 1;
        float coef = d.flags & 4 ? scale * expert_scale : scale;
        Quad p = read4(d.p, i, full, d.n), g = read4(d.g, i, grad32, d.n);
        Quad m = read4(d.m, i, full, d.n), v = read4(d.v, i, full, d.n);
        uint4 r;
        float rate = h.step;
        if (torch_math) {
            // Ordinary fused AdamW uses FP32 bias corrections and nearest rounding.
            h.step = rate / (1.f - powf(h.b1, float(step + adjust)));
            h.correction = sqrtf(1.f - powf(h.b2, float(step + adjust)));
        }
        if (!full && !torch_math) r = noise(mix(base ^ d.hash) & 0x3fffffff, unsigned(i));
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float grad = value(g, b, grad32);
            grad = (full || grad32) ? grad*coef : fp(rn(grad * fp(rn(coef))));
            float a = value(m,b,full), s = value(v,b,full), w = value(p,b,full);
            if (torch_math) {
                w = fmaf(-rate*h.decay, w, w);
                a = fmaf(h.b1, a, fmaf(-h.b1, grad, grad));
                s = fmaf(h.b2, s, fmaf(-h.b2, grad*grad, grad*grad));
            } else {
                a = fmaf(h.a1, grad, h.b1*a);
                s = fmaf(h.a2*grad, grad, h.b2*s);
                w *= h.decay;
            }
            w -= h.step*a/(sqrtf(s)/h.correction + h.eps);
            if (full) {
                p.values[b] = w;
                m.values[b] = a;
                v.values[b] = s;
            } else if (torch_math) {
                p.halfs[b] = rn(w);
                m.halfs[b] = rn(a);
                v.halfs[b] = rn(s);
            } else {
                unsigned bits = b == 0 ? r.x : b == 1 ? r.y : b == 2 ? r.z : r.w;
                p.halfs[b] = (__float_as_uint(w) + (bits & 65535u)) >> 16;
                m.halfs[b] = rn(a);
                v.halfs[b] = (__float_as_uint(s) + (bits >> 16)) >> 16;
            }
        }
        write4(d.p, i, p, full, d.n);
        write4(d.m, i, m, full, d.n);
        write4(d.v, i, v, full, d.n);
    }
}
