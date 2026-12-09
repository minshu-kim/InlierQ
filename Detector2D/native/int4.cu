// Compile to PTX with CUDA 11.8: nvcc -ptx -arch=compute_75 int4.cu -o int4.ptx
// No CUDA headers are needed. All buffers belong to PyTorch's current stream.
typedef unsigned short half_bits;
__device__ float as_float(half_bits h) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(h));
    return value;
}
__device__ half_bits as_half(float f) {
    half_bits h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

extern "C" __global__ void decode_w4(const unsigned char *packed, const half_bits *levels,
                                     half_bits *weight, int n, int k, int group_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / k, col = i % k;
    unsigned byte = packed[row * ((k + 1) / 2) + col / 2];
    int code = (byte >> (4 * (col & 1))) & 15;
    int group = row * ((k + group_size - 1) / group_size) + col / group_size;
    weight[i] = levels[16 * group + code];
}

// Pack consecutive input channels into 32-bit words in grouped NHWC order.
// Shifting unsigned A4 by 8 lets us use a signed-by-signed integer MMA.
template<bool Folded>
__device__ __forceinline__ void encode_impl(const void *input, const float *smooth,
        const float *scale, unsigned *packed, int nwords, int spatial, int groups,
        int cin_group, int words_group, int zero, int is_half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nwords) return;
    int word = i % words_group, g = i / words_group % groups;
    int pos = i / (words_group * groups) % spatial;
    int n = i / (words_group * groups) / spatial;
    unsigned result = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = word * 8 + j, q = zero;
        if (c < cin_group) {
            int ch = g * cin_group + c;
            int ix = (n * groups * cin_group + ch) * spatial + pos;
            float v = is_half ? as_float(((const half_bits *)input)[ix]) : ((const float *)input)[ix];
            float norm = (Folded ? v : v / smooth[ch]) / scale[0];
            // Shift after ties-to-even rounding, matching the saved affine quantizer.
            q = __float2int_rn(fminf(15.f - zero, fmaxf(-float(zero), norm))) + zero;
        }
        result |= unsigned((q - 8) & 15) << (4 * j);
    }
    packed[i] = result;
}

extern "C" __global__ void encode_a4(const void *input, const float *smooth,
        const float *scale, unsigned *packed, int nwords, int spatial, int groups,
        int cin_group, int words_group, int zero, int is_half) {
    encode_impl<false>(input, smooth, scale, packed, nwords, spatial, groups, cin_group, words_group, zero, is_half);
}

extern "C" __global__ void encode_folded_a4(const void *input, const float *smooth,
        const float *scale, unsigned *packed, int nwords, int spatial, int groups,
        int cin_group, int words_group, int zero, int is_half) {
    encode_impl<true>(input, smooth, scale, packed, nwords, spatial, groups, cin_group, words_group, zero, is_half);
}
