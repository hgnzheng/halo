union Scales {
    float4 raw[2];
    float val[8];
};
__device__ __forceinline__ Scales scales_at(const void* weight, int h, int full) {
    Scales s;
    if (full) {
        s.raw[0] = ((const float4*)weight)[2*h];
        s.raw[1] = ((const float4*)weight)[2*h+1];
    } else {
        Vec w = {((const float4*)weight)[h]};
        #pragma unroll
        for (int b = 0; b < 8; ++b) s.val[b] = fp(w.lane[b]);
    }
    return s;
}

extern "C" __global__ void residual_norm(const float4* x, const float4* residual, const void* weight,
                                         float4* y, float* inv, int width, float eps, int full) {
    int t = threadIdx.x;
    i64 base = i64(blockIdx.x) * width;
    Vec v[2];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int h = t + i*512;
        if (h < width) {
            v[i].raw = x[base+h];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float a = fp(v[i].lane[b]);
                ss += a*a;
            }
        }
    }
    float r = rsqrtf(block_sum(ss) / (8*width) + eps);
    if (!t) inv[blockIdx.x] = r;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int h = t + i*512;
        if (h < width) {
            Vec res = {residual[base+h]}, out;
            Scales scales = scales_at(weight, h, full);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float z = fp(v[i].lane[b])*r*(1.f + scales.val[b]);
                out.lane[b] = rn(fp(res.lane[b]) + fp(rn(z)));
            }
            y[base+h] = out.raw;
        }
    }
}

// A fixed number of row groups bounds the temporary storage for the weight gradient.
extern "C" __global__ void norm_grad(const float4* dy, const float4* x, const void* weight,
                                     const float* inv, float4* dx, float* partial, int rows, int width, int full) {
    float dw[2][8] = {};
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        float r = inv[row], dot = 0.f;
        i64 base = i64(row) * width;
        Vec v[2];
        float grad[2][8];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int h = threadIdx.x + i*512;
            if (h < width) {
                v[i].raw = x[base+h];
                Vec d = {dy[base+h]};
                Scales scales = scales_at(weight, h, full);
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    float z = fp(v[i].lane[b])*r, g = fp(d.lane[b]);
                    grad[i][b] = g*(1.f + scales.val[b]);
                    dot += grad[i][b]*z;
                    dw[i][b] += g*z;
                }
            }
        }
        float correction = block_sum(dot)/(8*width);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int h = threadIdx.x + i*512;
            if (h < width) {
                Vec out;
                #pragma unroll
                for (int b = 0; b < 8; ++b)
                    out.lane[b] = rn(r*(grad[i][b] - fp(v[i].lane[b])*r*correction));
                dx[base+h] = out.raw;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int h = threadIdx.x + i*512;
        if (h < width) {
            #pragma unroll
            for (int b = 0; b < 8; ++b) partial[(blockIdx.x*width+h)*8+b] = dw[i][b];
        }
    }
}

extern "C" __global__ void weight_grad(const float* partial, void* dw, int groups, int cols, int full) {
    int h = blockIdx.x*256 + threadIdx.x;
    if (h >= cols) return;
    float sum = 0.f;
    for (int g = 0; g < groups; ++g) sum += partial[g*cols+h];
    if (full) ((float*)dw)[h] = sum;
    else ((bf*)dw)[h] = rn(sum);
}

// Passing dy reconstructs the down-projection input and both derivatives together.
extern "C" __global__ void swiglu(const float4* gate, const float4* up, const float4* dy,
                                  float4* product, float4* dg, float4* du, int n) {
    int i = blockIdx.x*256 + threadIdx.x;
    if (i >= n) return;
    Vec g = {gate[i]}, u = {up[i]}, d, p, a, b;
    if (dy) d.raw = dy[i];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = fp(g.lane[j]), y = fp(u.lane[j]);
        float denom = 1.f + expf(-x);
        float act = fp(rn(x / denom));
        if (product) p.lane[j] = rn(act*y);
        if (dy) {
            float grad = fp(d.lane[j]), s = 1.f / denom;
            float da = fp(rn(grad*y));
            a.lane[j] = rn(da*s*fmaf(x, 1.f-s, 1.f));
            b.lane[j] = rn(grad*act);
        }
    }
    if (product) product[i] = p.raw;
    if (dy) {
        dg[i] = a.raw;
        du[i] = b.raw;
    }
}

// One block rotates one head and token. Read a strided view directly and
// write the head-major layout used by attention. Each product rounds to BF16.
extern "C" __global__ void rotate_qk(const bf* q, const bf* k, const bf* c, const bf* s,
                                    bf* oq, bf* ok, int heads, int qb, int qh, int qt,
                                    int kb, int kh, int kt, int cb, int ct, int sb, int st,
                                    float scale, int back) {
    int t = blockIdx.x, h = blockIdx.y, b = blockIdx.z, i = threadIdx.x;
    int j = i ^ 64;
    bool query = h < heads;
    int pos = query ? b*qb + h*qh + t*qt : b*kb + (h-heads)*kh + t*kt;
    const bf* src = (query ? q : k) + pos;
    float a = fp(src[i]), z = fp(src[j]);
    if (!back && query) {
        a = fp(rn(a*scale));
        z = fp(rn(z*scale));
    }
    float x = fp(rn(a * fp(c[b*cb + t*ct + i])));
    float y = fp(rn(z * fp(s[b*sb + t*st + (back ? j : i)])));
    bf out = rn(x + ((i < 64) != bool(back) ? -y : y));
    if (back && query) out = rn(fp(out)*scale);
    // Keep the head stride separate on Hopper to shorten the live ranges.
#if __CUDA_ARCH__ == 900
    int row = b*(query ? heads : gridDim.y-heads) + (query ? h : h-heads);
#else
    int row = query ? b*heads+h : b*(gridDim.y-heads)+h-heads;
#endif
    (query ? oq : ok)[(row*gridDim.x + t)*128 + i] = out;
}

// The gate may be the last column group of a packed QKV projection.
extern "C" __global__ void attention_gate(const float4* x, const float4* gate, float4* y, float4* sigmoid,
                                          int width, int stride, int n) {
    int i = blockIdx.x*256 + threadIdx.x;
    if (i >= n) return;
    int row = i / width;
    Vec v = {x[i]}, g = {gate[i + row*(stride-width)]}, p, s;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s.lane[j] = rn(1.f / (1.f + expf(-fp(g.lane[j]))));
        p.lane[j] = rn(fp(v.lane[j]) * fp(s.lane[j]));
    }
    sigmoid[i] = s.raw;
    y[i] = p.raw;
}
