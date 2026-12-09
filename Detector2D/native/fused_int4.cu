// Folded/disabled smoothing only. Keep FP16 rounding before the next A4 quantizer.
// Build the SM89 deployment kernel with scripts/build_native.sh.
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

// Accumulate signed 4-bit products in 32-bit integer registers.
typedef int Acc;
__device__ __forceinline__ void dot32(Acc &d0, Acc &d1, unsigned aw, unsigned bw) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d0), "+r"(d1) : "r"(aw), "r"(bw));
}

extern "C" __global__ void conv_s4(const unsigned *a, const unsigned *b,
        const int *correction, const float *ws, const float *xs, const float *bias,
        half_bits *out, int h, int w, int oh, int ow, int groups, int ocg, int words,
        int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw, int zero) {
    int lane = threadIdx.x % 32, row = lane / 4, quarter = lane % 4;
    int pos = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 + row;
    int n = blockIdx.z / groups, g = blockIdx.z % groups;
    int base_oc = blockIdx.y * 8;
    int b_col = base_oc + row;
    unsigned padding = unsigned((zero - 8) & 15) * 0x11111111u;
    Acc d0 = 0, d1 = 0;
    for (int r = 0; r < kh; ++r) {
        int iy = pos / ow * sh - ph + r * dh;
        for (int s = 0; s < kw; ++s) {
            int ix = pos % ow * sw - pw + s * dw;
            bool valid = pos < oh*ow && unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w);
            for (int k = quarter; k < words; k += 4) {
                unsigned aw = valid ? a[(((n*h+iy)*w+ix)*groups+g)*words+k] : padding;
                unsigned bw = b_col < ocg ? b[(((g*ocg+b_col)*kh+r)*kw+s)*words+k] : 0;
                dot32(d0, d1, aw, bw);
            }
        }
    }
    if (pos < oh*ow) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int oc = base_oc + 2 * quarter + j;
            if (oc >= ocg) continue;
            int channel = g * ocg + oc;
            int acc = (j ? d1 : d0) + correction[channel];
            out[((n*groups*ocg+channel)*oh*ow)+pos] =
                as_half(float(acc) * xs[0] * ws[channel] + bias[channel]);
        }
    }
}

// Input tile: 32 output positions by 32 input channels. Four warps reuse the
// packed words for 32 output channels without materializing a global A4 tensor.
template<bool emit_packed>
__device__ __forceinline__ void fused_body(const void *input, const float *smooth,
        const unsigned *weights, const int *correction, const float *ws, const float *xs,
        const float *bias, void *out, int h, int w, int oh, int ow, int groups,
        int cg, int ocg, int words, int kh, int kw, int sh, int sw, int ph, int pw,
        int dh, int dw, int zero, int is_half, const float *next_smooth, const float *next_scale, int next_zero) {
    __shared__ unsigned a[4][33];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    int row = lane / 4, quarter = lane % 4;
    int start = blockIdx.x * 32, pos = start + lane;
    int n = blockIdx.z / groups, g = blockIdx.z % groups;
    int first_oc = blockIdx.y * 32 + warp * 8;
    int oc = first_oc + row;
    unsigned padding = unsigned((zero - 8) & 15) * 0x11111111u;
    Acc d0[4] = {}, d1[4] = {};
    for (int r = 0; r < kh; ++r) {
        int iy = pos / ow * sh - ph + r * dh;
        for (int s = 0; s < kw; ++s) {
            int ix = pos % ow * sw - pw + s * dw;
            bool valid = pos < oh * ow && unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w);
            for (int k = 0; k < words; k += 4) {
                unsigned word = padding;
                if (valid) {
                    word = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c = (k + warp) * 8 + j, q = zero;
                        if (c < cg) {
                            int ch = g * cg + c;
                            int u = ((n * groups * cg + ch) * h + iy) * w + ix;
                            float v = is_half ? as_float(((const half_bits *)input)[u]) : ((const float *)input)[u];
                            float norm = v / xs[0];
                            q = __float2int_rn(fminf(15.f-zero, fmaxf(-float(zero), norm))) + zero;
                        }
                        word |= unsigned((q - 8) & 15) << (4 * j);
                    }
                }
                a[warp][lane] = word;
                __syncthreads();
                unsigned bw = oc < ocg ? weights[(((g * ocg + oc) * kh + r) * kw + s) * words + k + quarter] : 0;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned aw = a[quarter][8 * t + row];
                    dot32(d0[t], d1[t], aw, bw);
                }
                __syncthreads();
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int p = start + 8 * t + row;
        if (emit_packed) {
            // This path requires ungrouped convolutions and ocg divisible by 32.
            unsigned pair = 0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int ch = first_oc + 2 * quarter + j;
                int acc = (j ? d1[t] : d0[t]) + correction[ch];
                float v = as_float(as_half(float(acc) * xs[0] * ws[ch] + bias[ch]));
                float norm = fmaxf(0.f, v) / next_scale[0];
                int q = __float2int_rn(fminf(15.f-next_zero, fmaxf(-float(next_zero), norm))) + next_zero;
                pair |= unsigned((q - 8) & 15) << (4*j);
            }
            unsigned word = pair;
            #pragma unroll
            for (int i = 1; i < 4; ++i)
                word |= __shfl_sync(0xffffffffu, pair, (lane & ~3) + i) << (8*i);
            if (quarter == 0 && p < oh*ow)
                ((unsigned *)out)[(n*oh*ow + p)*(ocg/8) + first_oc/8] = word;
        } else {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int out_c = first_oc + 2 * quarter + j;
            if (p < oh * ow && out_c < ocg) {
                int ch = g * ocg + out_c;
                int acc = (j ? d1[t] : d0[t]) + correction[ch];
                ((half_bits *)out)[((n * groups * ocg + ch) * oh * ow) + p] =
                    as_half(float(acc) * xs[0] * ws[ch] + bias[ch]);
            }
        }
        }
    }
}

extern "C" __global__ void fused_conv_s4(const void *input, const float *smooth,
        const unsigned *weights, const int *correction, const float *ws, const float *xs,
        const float *bias, half_bits *out, int h, int w, int oh, int ow, int groups,
        int cg, int ocg, int words, int kh, int kw, int sh, int sw, int ph, int pw,
        int dh, int dw, int zero, int is_half) {
    fused_body<false>(input,smooth,weights,correction,ws,xs,bias,out,h,w,oh,ow,groups,cg,ocg,words,kh,kw,sh,sw,ph,pw,dh,dw,zero,is_half, nullptr,nullptr,0);
}

extern "C" __global__ void fused_conv_s4_relu_pack(const void *input, const float *smooth,
        const unsigned *weights, const int *correction, const float *ws, const float *xs,
        const float *bias, unsigned *out, int h, int w, int oh, int ow, int groups,
        int cg, int ocg, int words, int kh, int kw, int sh, int sw, int ph, int pw,
        int dh, int dw, int zero, int is_half, const float *next_smooth, const float *next_scale, int next_zero) {
    fused_body<true>(input,smooth,weights,correction,ws,xs,bias,out,h,w,oh,ow,groups,cg,ocg,words,kh,kw,sh,sw,ph,pw,dh,dw,zero,is_half, next_smooth,next_scale,next_zero);
}

// Emit eight signed A4 values per word in the next convolution's input layout.
extern "C" __global__ void conv_s4_relu_pack(const unsigned *a, const unsigned *b,
        const int *correction, const float *ws, const float *xs, const float *bias,
        unsigned *out, const float *next_smooth, const float *next_scale, int next_zero, int h, int w, int oh, int ow, int groups, int ocg, int words,
        int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw, int zero) {
    int lane = threadIdx.x % 32, row = lane / 4, quarter = lane % 4;
    int pos = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 + row;
    int n = blockIdx.z / groups, g = blockIdx.z % groups;
    int base_oc = blockIdx.y * 8;
    int b_col = base_oc + row;
    unsigned padding = unsigned((zero - 8) & 15) * 0x11111111u;
    Acc d0 = 0, d1 = 0;
    for (int r = 0; r < kh; ++r) {
        int iy = pos / ow * sh - ph + r * dh;
        for (int s = 0; s < kw; ++s) {
            int ix = pos % ow * sw - pw + s * dw;
            bool valid = pos < oh*ow && unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w);
            for (int k = quarter; k < words; k += 4) {
                unsigned aw = valid ? a[(((n*h+iy)*w+ix)*groups+g)*words+k] : padding;
                unsigned bw = b_col < ocg ? b[(((g*ocg+b_col)*kh+r)*kw+s)*words+k] : 0;
                dot32(d0, d1, aw, bw);
            }
        }
    }
    // Lowered only across a sole ReLU consumer with ungrouped, 32-aligned channels.
    unsigned pair = 0;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int oc = base_oc + 2 * quarter + j;
        int acc = (j ? d1 : d0) + correction[oc];
        float v = as_float(as_half(float(acc) * xs[0] * ws[oc] + bias[oc]));
        float norm = fmaxf(0.f, v) / next_scale[0];
        int q = __float2int_rn(fminf(15.f-next_zero, fmaxf(-float(next_zero), norm))) + next_zero;
        pair |= unsigned((q - 8) & 15) << (4*j);
    }
    unsigned word = pair;
    #pragma unroll
    for (int i = 1; i < 4; ++i)
        word |= __shfl_sync(0xffffffffu, pair, (lane & ~3) + i) << (8*i);
    if (quarter == 0 && pos < oh*ow)
        out[(n*oh*ow + pos)*(ocg/8) + base_oc/8] = word;
}
