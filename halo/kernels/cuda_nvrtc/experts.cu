// BF16 row operations. Aligned transfers carry eight adjacent channels.
#ifdef __CUDACC__
#define _CG_LIMIT_INCLUDED_DEPENDENCIES
#include <cooperative_groups.h>
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#include <cstring>
#define INLINE inline
#endif
using I = long long;
using BF = unsigned short;
constexpr unsigned warp_mask = ~0u;

INLINE float read(BF x) {
#ifdef __CUDACC__
    return __uint_as_float(unsigned(x) << 16);
#else
    unsigned u = unsigned(x) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

INLINE BF pack(float x) {
#ifdef __CUDACC__
    BF y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
#else
    unsigned u;
    memcpy(&u, &x, 4);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
#endif
}

INLINE float bf(float x) { return read(pack(x)); }
struct Activation {float y, dg, du;};

INLINE Activation geglu(float g, float u, float dy) {
    constexpr float c = 0.7978845608028654f, h = 0.044715f;
    float t = tanhf(c * (g + h*g*g*g));
    float a = 0.5f*g*(1.f+t);
    float d = 0.5f*(1.f+t) + 0.5f*g*(1.f-t*t)*(c*(1.f+3.f*h*(g*g)));
    return {a*u, dy*u*d, dy*a};
}

INLINE Activation swiglu(float g, float u, float dy, float alpha, float limit) {
    float a = g > limit ? limit : g;
    float b = (u < -limit ? -limit : u > limit ? limit : u) + 1.f;
    float s = 1.f / (1.f + expf(-a*alpha));
    return {a*s*b, g <= limit ? dy*b*(s+a*alpha*s*(1.f-s)) : 0.f,
            fabsf(u) <= limit ? dy*(a*s) : 0.f};
}

INLINE float rms_grad(float g, float unit, float mean, float inv) {
    return (g - unit*mean) * inv;
}

#if defined(__CUDACC__) || defined(HOST_LANES)
struct alignas(8) Quad { BF v[4]; };
union Vec { float4 f; float v[4]; };
INLINE Vec load(const BF* ptr) {
    Quad q = *reinterpret_cast<const Quad*>(ptr);
    return {make_float4(read(q.v[0]), read(q.v[1]), read(q.v[2]), read(q.v[3]))};
}
INLINE void store(BF* ptr, Vec a) {
    *reinterpret_cast<Quad*>(ptr) = {{pack(a.f.x),pack(a.f.y),pack(a.f.z),pack(a.f.w)}};
}
#ifndef __CUDACC__
struct alignas(16) uint4 { unsigned x, y, z, w; };
#endif
union Pack {
    uint4 raw;
    Quad half[2];
    BF v[8];
};

INLINE bool aligned(const BF* p) { return (reinterpret_cast<I>(p) & 15) == 0; }

// The launcher guarantees four-channel alignment even for sliced projections.
INLINE Pack fetch8(const BF* p, int left) {
    Pack a = {};
    if (left >= 8) {
        if (aligned(p)) a.raw = *reinterpret_cast<const uint4*>(p);
        else {
            a.half[0] = *reinterpret_cast<const Quad*>(p);
            a.half[1] = *reinterpret_cast<const Quad*>(p+4);
        }
    } else {
        #pragma unroll
        for (int j=0; j<4; ++j) a.v[j] = p[j];
    }
    return a;
}

INLINE void write8(BF* p, Pack a, int left) {
    if (left >= 8) {
        if (aligned(p)) *reinterpret_cast<uint4*>(p) = a.raw;
        else {
            *reinterpret_cast<Quad*>(p) = a.half[0];
            *reinterpret_cast<Quad*>(p+4) = a.half[1];
        }
    } else {
        #pragma unroll
        for (int j=0; j<4; ++j) p[j] = a.v[j];
    }
}

// Reduce the same eight partial sums for 32 single lanes or 16 pairs per group.
INLINE float finish_sum(float v, int group_size) {
    __shared__ float parts[8];
    if (threadIdx.x % group_size == 0) parts[threadIdx.x/group_size] = v;
    __syncthreads();
    v = parts[threadIdx.x%8];
    __syncthreads();
    for (int d=4; d; d>>=1) v += __shfl_xor_sync(warp_mask,v,d);
    return v;
}

// Input IDs already carry the router's tie order. Reuse the host counts from transport.
// Each block owns complete tokens and never reads another block's inverse map.
extern "C" __global__ void route(const I* ids, const float* weights, const BF* x, BF* sorted,
    int* hist, int* offsets, I* inverse, int* dest, I* tokens, I* groups, void* gates,
    int rows, int k, int experts, int width, int pitch, int live, int packed, int fp) {
    __shared__ int count[256], per_warp[8][256], sums[8];
    const int t = threadIdx.x, w = t / 32, lane = t % 32, b = blockIdx.x;
    // Give the first remainder blocks one extra row. Every product is bounded by rows.
    const int blocks = gridDim.x, chunk = rows / blocks, extra = rows % blocks;
    const int start = chunk*b + min(b, extra), end = start + chunk + (b < extra);
    count[t] = 0;
    __syncthreads();
    {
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
        if (t < experts) offsets[t] = prefix;
        // The last element is the allocation check consumed by the asynchronous assertion.
        if (t == 255) offsets[experts] = prefix == live;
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
                tokens[dest] = packed ? i : i/k;
                groups[dest] = e;
                if (fp) ((float*)gates)[dest] = weights[i];
                else ((BF*)gates)[dest] = pack(weights[i]);
            }
        } else if (i < end*k) inverse[i] = live;
        __syncthreads();
    }
    for (int i = start*k+w; i < end*k; i += 8) {
        I dst = inverse[i];
        if (dst >= live) continue;
        const BF* src = x + I(i/k)*pitch;
        BF* out = sorted + dst*width;
        if (aligned(src) && aligned(out)) {
            #pragma unroll 2
            for (int c=lane; c<width/8; c+=32)
                reinterpret_cast<uint4*>(out)[c] = reinterpret_cast<const uint4*>(src)[c];
            if (lane < width%8) out[width/8*8+lane] = src[width/8*8+lane];
        } else {
            #pragma unroll 1
            for (int c=lane; c<width/4; c+=32)
                reinterpret_cast<Quad*>(out)[c] = reinterpret_cast<const Quad*>(src)[c];
        }
    }
    __syncthreads();
    for (int r=start+t; r<end; r+=256) {
        // Keep the per-token insertion sort in registers for every supported top-k.
        // Missing lanes sort after all valid rows, just like the transport sentinel.
        int v[8];
        #pragma unroll
        for (int j=0; j<8; ++j) {
            int a = j<k ? int(inverse[r*k+j]) : live;
            if (j<k && !packed) dest[r*k+j] = a;
            #pragma unroll
            for (int i=0; i<j; ++i) {
                int prev = v[i];
                v[i] = min(a, prev);
                a = max(a, prev);
            }
            v[j] = a;
        }
        #pragma unroll
        for (int j=0; j<8; ++j)
            if (j<k) inverse[r*k+j] = v[j];
    }
}

INLINE float scale(const void* gates, I p, int fp) {
    return gates ? (fp ? ((const float*)gates)[p] : read(((const BF*)gates)[p])) : 1.f;
}
INLINE Pack expert(const BF* y, I p, int stride, I c, const BF* bias, const I* groups, int width) {
    Pack v = fetch8(y+p*stride+c, width-c);
    if (bias) {
        Pack b = fetch8(bias+groups[p]*width+c, width-c);
        #pragma unroll
        for (int j=0; j<8; ++j) v.v[j] = pack(read(v.v[j])+read(b.v[j]));
    }
    return v;
}

extern "C" __global__ void combine(const BF* y, const I* inverse, const void* gates,
    const BF* bias, const I* groups, BF* out, int n, int rows, int k, int width, int stride, int fp) {
    I r = blockIdx.x;
    if (r >= rows) return;
    for (I c=8*threadIdx.x; c<width; c+=2048) {
        float acc[8] = {};
        for (int j=0; j<k; ++j) {
            I p = inverse[r*k+j];
            if (p<0 || p>=n) continue;
            Pack v = expert(y,p,stride,c,bias,groups,width);
            float a = scale(gates,p,fp);
            #pragma unroll
            for (int t=0; t<8; ++t) acc[t] += read(v.v[t])*a;
        }
        Pack result;
        #pragma unroll
        for (int t=0; t<8; ++t) result.v[t] = pack(acc[t]);
        write8(out+r*width+c,result,width-c);
    }
}

extern "C" __global__ void scatter_grad(const BF* grad, const BF* y, const void* gates, const I* idx,
    const BF* bias, const I* groups, BF* de, float* dw, int width, int stride, int pitch, int packed_k, int fp) {
    I row = blockIdx.x, slot = idx[row];
    // The launcher bounds packed slot counts. Unpacked row indices stay 64-bit.
    I token = packed_k ? unsigned(slot)/unsigned(packed_k) : slot;
    // Keep adjacent four-channel sums separate across successive 1024-channel tiles.
    float dot[2] = {}, a = scale(gates,row,fp);
    for (I c=8*threadIdx.x; c<width; c+=1024) {
        Pack g = {}, v = {};
        if (slot>=0) {
            g = fetch8(grad+token*pitch+c,width-c);
            v = expert(y,row,stride,c,bias,groups,width);
        }
        #pragma unroll
        for (int t=0; t<8; ++t) {
            float x = read(g.v[t]);
            dot[t/4] += x*read(v.v[t]);
            g.v[t] = pack(x*a);
        }
        write8(de+row*width+c,g,width-c);
    }
    // Halving the shuffle distances preserves the original 32-lane tree.
    // Only the final addition pairs the even and odd sums held by one thread.
    for (int d=8; d; d>>=1) {
        dot[0] += __shfl_xor_sync(warp_mask,dot[0],d);
        dot[1] += __shfl_xor_sync(warp_mask,dot[1],d);
    }
    float d = finish_sum(dot[0]+dot[1],16);
    if (!threadIdx.x && slot>=0) dw[packed_k ? slot : row] = packed_k ? bf(d) : d;
}

// GeGLU accepts separate matrices and row-strided halves. SwiGLU also accepts interleaved pairs.
extern "C" __global__ void glu(const BF* gate, const BF* up, const BF* bg, const BF* bu, const I* groups,
    BF* y, const BF* dy, BF* dg, BF* du, int rows, int width, int sg, int su, int sdg, int sdu,
    int clamped, float alpha, float limit) {
    I r = blockIdx.x;
    if (r >= rows) return;
    for (I c=8*threadIdx.x; c<width; c+=2048) {
        I i = r*width+c;
        int left = width-c;
        Pack g, u, da={}, db={}, d={}, z;
        if (up) {
            g = fetch8(gate+r*sg+c,left);
            u = fetch8(up+r*su+c,left);
        } else {
            Pack lo = fetch8(gate+2*i,8), hi = {};
            if (left>=8) hi = fetch8(gate+2*i+8,8);
            #pragma unroll
            for (int j=0; j<4; ++j) {
                g.v[j] = lo.v[2*j]; u.v[j] = lo.v[2*j+1];
                g.v[j+4] = hi.v[2*j]; u.v[j+4] = hi.v[2*j+1];
            }
        }
        if (bg) {
            da = fetch8(bg+groups[r]*width+c,left);
            db = fetch8(bu+groups[r]*width+c,left);
        }
        if (dy) d = fetch8(dy+i,left);
        #pragma unroll
        for (int j=0; j<8; ++j) {
            float a=read(g.v[j]), b=read(u.v[j]);
            if (bg) {a=bf(a+read(da.v[j])); b=bf(b+read(db.v[j]));}
            Activation act = clamped ? swiglu(a,b,read(d.v[j]),alpha,limit) : geglu(a,b,read(d.v[j]));
            z.v[j]=pack(act.y); g.v[j]=pack(act.dg); u.v[j]=pack(act.du);
        }
        if (y) write8(y+i,z,left);
        if (dy) {
            if (up) {
                write8(dg+r*sdg+c,g,left);
                write8(du+r*sdu+c,u,left);
            } else {
                Pack lo, hi;
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    lo.v[2*j]=g.v[j]; lo.v[2*j+1]=u.v[j];
                    hi.v[2*j]=g.v[j+4]; hi.v[2*j+1]=u.v[j+4];
                }
                write8(dg+2*i,lo,8);
                if (left>=8) write8(dg+2*i+8,hi,8);
            }
        }
    }
}

// Four packs per thread cover up to 4096 channels. Padded channels contribute zero to each sum.
struct Row {
    Vec q[4];
    INLINE float dot(const Row& b) const {
        float v=0.f;
        #pragma unroll
        for (int j=0;j<4;++j)
            #pragma unroll
            for (int h=0;h<4;++h) v+=q[j].v[h]*b.q[j].v[h];
        for (int d=16; d; d>>=1) v += __shfl_xor_sync(warp_mask,v,d);
        return finish_sum(v,32);
    }
    INLINE float normalize(float eps,int width) {
        float inv=rsqrtf(dot(*this)/width+eps);
        #pragma unroll
        for (int j=0;j<4;++j)
            #pragma unroll
            for (int h=0;h<4;++h) q[j].v[h]*=inv;
        return inv;
    }
    INLINE void fetch(const BF* p,int width) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            int c=4*threadIdx.x+1024*j;
            q[j]=c<width ? load(p+c) : Vec{};
        }
    }
    INLINE void backward(const Row& unit, float inv, const BF* w, BF* dx, float* dw, int width, bool first) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            int c=4*threadIdx.x+1024*j;
            if (c<width) {
                Vec a=load(w+c), part={};
                // Each block owns its partial. Initialize the first contribution in registers.
                if (!first) part.f=*reinterpret_cast<float4*>(dw+c);
                #pragma unroll
                for (int h=0;h<4;++h) {
                    part.v[h]+=unit.q[j].v[h]*q[j].v[h];
                    q[j].v[h]*=a.v[h];
                }
                *reinterpret_cast<float4*>(dw+c)=part.f;
            }
        }
        float mean=dot(unit)/width;
        #pragma unroll
        for (int j=0;j<4;++j) {
            int c=4*threadIdx.x+1024*j;
            if (c<width) {
                #pragma unroll
                for (int h=0;h<4;++h) q[j].v[h]=bf(rms_grad(q[j].v[h],unit.q[j].v[h],mean,inv));
                if (dx) store(dx+c,q[j]);
            }
        }
    }
};

extern "C" __global__ void residual(const BF* a, const BF* b, const BF* r, const BF* wa, const BF* wb,
    const BF* w, const void* factor, BF* y, const BF* grad, BF* da, BF* db, BF* dr, float* partial,
    int rows, int width, int fp, float eps) {
    I step=I(gridDim.x)*width;
    float scalar=scale(factor,0,fp);
    for (int row=blockIdx.x;row<rows;row+=gridDim.x) {
        I off=I(row)*width;
        Row u,ua,ub;
        float ia=0,ib=0;
        u.fetch(a+off,width);
        if (b) {
            ua=u;
            ub.fetch(b+off,width);
            ia=ua.normalize(eps,width);
            ib=ub.normalize(eps,width);
            #pragma unroll
            for (int j=0;j<4;++j) {
                int c=4*threadIdx.x+1024*j;
                if (c<width) {
                    Vec va=load(wa+c),vb=load(wb+c);
                    #pragma unroll
                    for (int h=0;h<4;++h)
                        u.q[j].v[h]=bf(bf(ua.q[j].v[h]*va.v[h])+bf(ub.q[j].v[h]*vb.v[h]));
                }
            }
        }
        float inv=u.normalize(eps,width);
        Row d={};
        #pragma unroll
        for (int j=0;j<4;++j) {
            int c=4*threadIdx.x+1024*j;
            if (c<width) {
                if (!grad) {
                    Vec val=load(r+off+c),weight=load(w+c);
                    #pragma unroll
                    for (int h=0;h<4;++h) val.v[h]=bf(val.v[h]+bf(u.q[j].v[h]*weight.v[h]))*scalar;
                    store(y+off+c,val);
                } else {
                    Vec val=load(grad+off+c);
                    #pragma unroll
                    for (int h=0;h<4;++h) val.v[h]=bf(val.v[h]*scalar);
                    d.q[j]=val;
                    store(dr+off+c,val);
                }
            }
        }
        if (grad) {
            float* base=partial+I(blockIdx.x)*width;
            d.backward(u,inv,w,b ? nullptr : da+off,base,width,row==blockIdx.x);
            if (b) {
                Row other=d;
                d.backward(ua,ia,wa,da+off,base+step,width,row==blockIdx.x);
                other.backward(ub,ib,wb,db+off,base+2*step,width,row==blockIdx.x);
            }
        }
    }
}
#endif
