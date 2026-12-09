// Native INT4 CUTLASS 3.2.1 backend for SM80-class Tensor Cores on RTX 4090.
// The C ABI uses PyTorch's current stream and caller-owned, graph-capturable buffers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <stdint.h>

using S4 = cutlass::int4b_t;
using HWC = cutlass::layout::TensorNHWC;
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
using TB = cutlass::gemm::GemmShape<128,128,128>;
using Warp = cutlass::gemm::GemmShape<64,64,128>;
using MMA = cutlass::gemm::GemmShape<16,8,64>;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Store = cutlass::epilogue::thread::LinearCombination<int32_t,4,int32_t,int32_t>;
using Gemm = cutlass::gemm::device::Gemm<S4,RM,S4,CM,int32_t,RM,int32_t,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,MMA,Store,Swizzle,3,
    32,32,false,cutlass::arch::OpMultiplyAddSaturate>;
using Fprop = cutlass::conv::device::ImplicitGemmConvolution<
    cutlass::conv::kernel::DefaultConv2dFprop<S4,HWC,S4,HWC,int32_t,HWC,int32_t,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,MMA,Store,Swizzle,3,
    cutlass::arch::OpMultiplyAddSaturate,cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel>;

template<class Op>
int execute(typename Op::Arguments const &args, cudaStream_t stream) {
    auto s = Op::can_implement(args);
    if (s != cutlass::Status::kSuccess) return int(s);
    if (Op::get_workspace_size(args) != 0) return -1;
    Op op;
    return int(op(args, nullptr, stream));
}

extern "C" const char *iq_status(int n) {
    return n == -1 ? "unexpected split-K workspace" : cutlassGetStatusString(cutlass::Status(n));
}
extern "C" int iq_abi() { return 2; }

// a is dense [G,N,H,W,C/8] and b is [G,K,R,S,C/8]. C,K include zero-padded lanes.
extern "C" int iq_compute(unsigned const *a, unsigned const *b, int32_t *acc,
    int n,int h,int w,int c,int k,int g,int r,int s,int ph,int pw,int sh,int sw,
    int dh,int dw,int oh,int ow,cudaStream_t stream) {
    bool gemm = r==1 && s==1 && sh==1 && sw==1 && ph==0 && pw==0;
    for (int i=0; i<g; ++i) {
        auto A = reinterpret_cast<S4 const *>(a + int64_t(i)*n*h*w*(c/8));
        auto B = reinterpret_cast<S4 const *>(b + int64_t(i)*k*r*s*(c/8));
        auto D = acc + int64_t(i)*n*oh*ow*k;
        int status;
        if (gemm) {
            Gemm::Arguments args({n*h*w,k,c},{A,RM(c)},{B,CM(c)},{D,RM(k)},{D,RM(k)},{1,0});
            status = execute<Gemm>(args,stream);
        } else {
            cutlass::Tensor4DCoord x(n,h,w,c), wt(k,r,s,c), y(n,oh,ow,k);
            cutlass::conv::Conv2dProblemSize problem(x,wt,{ph,ph,pw,pw},{sh,sw},{dh,dw},y,
                cutlass::conv::Mode::kCrossCorrelation,1);
            // Fprop's TensorRefA/B are non-const in this release; neither operand is written.
            Fprop::Arguments args(problem,{const_cast<S4*>(A),HWC::packed(x)},
                {const_cast<S4*>(B),HWC::packed(wt)},{D,HWC::packed(y)},{D,HWC::packed(y)},{1,0});
            status = execute<Fprop>(args,stream);
        }
        if (status) return status;
    }
    return 0;
}

template<bool Pack, bool Folded = false>
__global__ void finish(int32_t const *acc,int32_t const *corr,float const *ws,
    float const *xs,float const *bias,void *out,float const *next_smooth,
    float const *next_xs,int nz,int n,int h,int w,int g,int oc,int padded,int count) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=count) return;
    // Packed chains use ungrouped, 32-aligned channels (checked by the caller).
    int channels=g*oc, units=Pack ? channels/8 : channels;
    int c0=Pack ? (t%units)*8 : t%units;
    int pixel=t/units, batch=pixel/(h*w), pos=pixel%(h*w);
    unsigned bits=0;
    #pragma unroll
    for(int j=0;j<(Pack?8:1);++j) {
        int ch=c0+j;
        int v=acc[((int64_t(ch/oc)*n*h*w+pixel)*padded)+ch%oc]+corr[ch];
        __half val=__float2half_rn(float(v)*xs[0]*ws[ch]+bias[ch]);
        if(Pack) {
            float v=fmaxf(0.f,__half2float(val));
            float q=(Folded ? v : v/next_smooth[ch])/next_xs[0];
            int code=__float2int_rn(fminf(15.f-nz,fmaxf(-float(nz),q)))+nz;
            bits |= unsigned((code-8)&15)<<(4*j);
        } else {
            reinterpret_cast<__half*>(out)[(int64_t(batch)*channels+ch)*h*w+pos]=val;
        }
    }
    if(Pack) reinterpret_cast<unsigned*>(out)[t]=bits;
}
extern "C" int iq_finish(int32_t const *acc,int32_t const *corr,float const *ws,float const *xs,
    float const *bias,void *out,float const *ns,float const *nx,int nz,int n,int h,int w,
    int g,int oc,int padded,int pack,cudaStream_t stream) {
    int count=n*h*w*(g*oc/(pack?8:1));
    int grid=(count-1)/256+1;
    if(pack && !ns) finish<true,true><<<grid,256,0,stream>>>(acc,corr,ws,xs,bias,out,ns,nx,nz,n,h,w,g,oc,padded,count);
    else if(pack) finish<true><<<grid,256,0,stream>>>(acc,corr,ws,xs,bias,out,ns,nx,nz,n,h,w,g,oc,padded,count);
    else finish<false><<<grid,256,0,stream>>>(acc,corr,ws,xs,bias,out,ns,nx,nz,n,h,w,g,oc,padded,count);
    return int(cudaGetLastError());
}
