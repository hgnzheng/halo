// Process eight neighboring columns. The exchange is peer-major in both directions.
// Recompute the rounded tanh in backward so no intermediate spans the CE reduction.
extern "C" __global__ void softcap(const float4* raw, const float4* grad, float4* out,
                                   int width, int rows, int peers, float scale, float cap) {
    int col = blockIdx.x*256 + threadIdx.x;
    if (col >= width) return;
    int row = blockIdx.y, peer = blockIdx.z;
    int src = (peer*rows + row)*width + col;
    int dst = (row*peers + peer)*width + col;
    Vec x = {raw[src]}, d, y;
    if (grad) d.raw = grad[dst];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float scaled = fp(rn(fp(x.lane[j])*scale));
        float t = fp(rn(tanhf(fp(rn(scaled/cap)))));
        if (grad) {
            float g = fp(rn(fp(d.lane[j])*cap));
            g = fp(rn(g*(1.f-t*t)));
            y.lane[j] = rn(fp(rn(g/cap))*scale);
        } else {
            y.lane[j] = rn(t*cap);
        }
    }
    out[grad ? src : dst] = y.raw;
}
