// Four-tap causal convolution before the state scan. Gated group RMS follows the scan.
#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <cmath>
#include <cstring>
#define INLINE inline
#endif
using BF = unsigned short;
using I = long long;
constexpr int channels = 6144, stride = 10304, chunk = 16;
INLINE float read(BF x) {
    unsigned u = unsigned(x) << 16;
#ifdef __CUDACC__
    return __uint_as_float(u);
#else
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
INLINE float weight(const void* p, int i, int fp32) {
    return fp32 ? ((const float*)p)[i] : read(((const BF*)p)[i]);
}
INLINE float silu(float x) { return x / (1.f + expf(-x)); }
INLINE float dsilu(float x, float dy) {
    float s = 1.f / (1.f + expf(-x));
    return dy * s * (1.f + x * (1.f - s));
}
INLINE float pre(const BF* x, const BF* w, BF b, const int* id, int t, float* taps) {
    float v = read(b);
    bool same = true;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        same = same && t>=j && (!id || id[0]==id[-j]);
        taps[j] = same ? read(x[-j*stride]) : 0.f;
        v += taps[j]*read(w[3-j]);
    }
    return v;
}
INLINE float delta(float dt, float bias, float low, float high, const float* grad) {
    float a = read(pack(dt + read(pack(bias))));
    float s = read(pack(a > 20.f ? a : log1pf(expf(a))));
    if (!grad) return fminf(high, fmaxf(low, s));
    if (s < low || s > high) return 0.f;
    float g = read(pack(*grad));
    if (a > 20.f) return g;
    float e = expf(a);
    return read(pack(g * e / (1.f + e)));
}

// Give the scan contiguous X, B and C planes. A block never crosses a plane boundary.
template <typename T>
INLINE T* scan_channel(T* x, T* b, T* c, I row, int ch) {
    if (ch < 4096) return x + row*4096 + ch;
    if (ch < 5120) return b + row*1024 + (ch-4096);
    return c + row*1024 + (ch-5120);
}

// Reverse scan of the halo of three future positions. A run boundary clears all delayed gradients.
INLINE void channel_grad(const BF* p, const BF* w, BF b, const int* ids, const BF* dy, int pitch,
                         BF* dp, float* sums, int length, int first, int last) {
    float delay[3] = {}, acc[5] = {};
    for (int t = (last+3 < length ? last+3 : length)-1; t>=first; --t) {
        I r = I(t)*stride;
        float taps[4];
        float a = pre(p+r,w,b,ids ? ids+t : nullptr,t,taps);
        float g = dsilu(a,read(dy[I(t)*pitch]));
        if (ids && t+1 < length && ids[t]!=ids[t+1]) delay[0]=delay[1]=delay[2]=0;
        if (t<last) {
            float dx = g*read(w[3]);
            #pragma unroll
            for (int j=0; j<3; ++j) dx += delay[j]*read(w[2-j]);
            dp[r] = pack(dx);
            #pragma unroll
            for (int j=0; j<4; ++j) acc[3-j] += g*taps[j];
            acc[4] += g;
        }
        delay[2]=delay[1]; delay[1]=delay[0]; delay[0]=g;
    }
    for (int j=0; j<5; ++j) sums[j*channels]=acc[j];
}

INLINE float rms_grad(float gn,float v,float inv,float dot) {
    return gn*inv - v*(dot*(inv*inv*inv)/512.f);
}

#ifdef __CUDACC__
extern "C" __global__ void conv(const BF* p, const BF* w, const BF* bias, const void* dt,
                               const int* ids, BF* x, BF* key, BF* query, float* step,
                               int length, int fp, float lo, float hi) {
    I row = blockIdx.x / 25;
    int c = blockIdx.x % 25 * 256 + threadIdx.x;
    if (c<channels) {
        float taps[4];
        // The block index divided by 25 fits in int. Only the address products need 64 bits.
        int position = int(row) % length;
        float v = pre(p+row*stride+4096+c,w+c*4,bias[c],ids ? ids+row : nullptr,position,taps);
        *scan_channel(x,key,query,row,c)=pack(silu(v));
    } else if (c<channels+64) {
        int h = c-channels;
        step[row*64+h] = delta(read(p[row*stride+10240+h]),weight(dt,h,fp),lo,hi,nullptr);
    }
}

extern "C" __global__ void conv_grad(const BF* p, const BF* w, const BF* bias, const void* dt,
    const int* ids, const BF* dx, const BF* dk, const BF* dq, const BF* dg, const float* ds,
    BF* dp, float* sums, int length, int tiles, int fp, float lo, float hi) {
    int tile = blockIdx.x / 49, c = blockIdx.x % 49 * 128 + threadIdx.x;
    I base = I(tile / tiles)*length;
    int first = tile % tiles * chunk, last = min(first+chunk,length);
    float* partial = sums + I(tile)*30784;
    if (c<channels) {
        I off = base*stride+4096+c;
        const BF* dy = scan_channel(dx,dk,dq,base,c);
        channel_grad(p+off,w+4*c,bias[c],ids ? ids+base : nullptr,dy,c<4096 ? 4096 : 1024,
                     dp+off,partial+c,length,first,last);
        if (c<4096)
            for (I r=base+first; r<base+last; ++r) dp[r*stride+c] = dg[r*4096+c];
    } else if (c<channels+64) {
        int h = c-channels;
        float sum=0;
        for (I r=base+first; r<base+last; ++r) {
            float g = delta(read(p[r*stride+10240+h]),weight(dt,h,fp),lo,hi,ds+r*64+h);
            dp[r*stride+10240+h] = pack(g);
            sum += g;
        }
        partial[30720+h] = sum;
    }
}

INLINE float reduce(float x) {
    __shared__ float sums[8];
    int t = threadIdx.x;
    for (int s=16; s; s/=2) x += __shfl_xor_sync(~0u,x,s);
    if (!(t%32)) sums[t/32]=x;
    __syncthreads();
    x = sums[t%8];
    __syncthreads();
    for (int s=4; s; s/=2) x += __shfl_xor_sync(~0u,x,s);
    return x;
}

template<bool backward>
INLINE void grouped(const float* x, const BF* gate, const void* w, BF* y, const BF* dy, float* dx, BF* dg,
                    float* part, int rows, int width, int pitch, int fp, float eps) {
    constexpr int batch = backward ? 8 : 1;
    int tile = blockIdx.x/(width/512);
    int c = blockIdx.x%(width/512)*512+threadIdx.x;
    float dw0=0,dw1=0;
    float a = weight(w,c,fp), b = weight(w,c+256,fp);
    for (int r=tile*batch; r<min(rows,(tile+1)*batch); ++r) {
        I i = I(r)*width+c, z = I(r)*pitch+c;
        float z0=read(gate[z]), z1=read(gate[z+256]);
        float s0=silu(z0), s1=silu(z1);
        float v0=x[i]*s0, v1=x[i+256]*s1;
        float inv=rsqrtf(reduce(v0*v0+v1*v1)/512.f+eps);
        if (backward) {
            float g0=read(dy[i]), g1=read(dy[i+256]);
            float dot=reduce(g0*a*v0+g1*b*v1);
            float d0=rms_grad(g0*a,v0,inv,dot), d1=rms_grad(g1*b,v1,inv,dot);
            dx[i]=d0*s0; dx[i+256]=d1*s1;
            dg[i]=pack(dsilu(z0,d0*x[i])); dg[i+256]=pack(dsilu(z1,d1*x[i+256]));
            dw0+=g0*(v0*inv); dw1+=g1*(v1*inv);
        } else {
            y[i]=pack(v0*inv*a); y[i+256]=pack(v1*inv*b);
        }
    }
    if (backward) {
        part[I(tile)*width+c]=dw0;
        part[I(tile)*width+c+256]=dw1;
    }
}

extern "C" __global__ void gated_rms(const float* x,const BF* gate,const void* w,BF* y,
                               int rows,int width,int pitch,int fp,float eps) {
    grouped<false>(x,gate,w,y,nullptr,nullptr,nullptr,nullptr,rows,width,pitch,fp,eps);
}
extern "C" __global__ void norm_grad(const float* x,const BF* gate,const void* w,const BF* dy,
                                    float* dx,BF* dg,float* part,int rows,int width,int pitch,int fp,float eps) {
    grouped<true>(x,gate,w,nullptr,dy,dx,dg,part,rows,width,pitch,fp,eps);
}
#endif
