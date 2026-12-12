using bf = unsigned short;
using i64 = long long;
using u64 = unsigned long long;
union Vec {
    float4 raw;
    bf lane[8];
};
__device__ __forceinline__ float fp(bf x) { return __uint_as_float(unsigned(x) << 16); }
__device__ __forceinline__ bf rn(float x) {
#ifdef __CUDA_ARCH__
    bf out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
#else
    unsigned bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (bits + 0x7fffU + ((bits >> 16) & 1)) >> 16;
#endif
}
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ __forceinline__ float block_sum(float x) {
    __shared__ float sums[16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    x = warp_sum(x);
    if (lane == 0) sums[warp] = x;
    __syncthreads();
    x = warp_sum(lane < (blockDim.x >> 5) ? sums[lane] : 0.f);
    __syncthreads();
    return x;
}
