#include <algorithm>
#include <cassert>
#include <cstdint>
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

struct Args {
    int8_t *q,*k,*v;
    half *out;
    float *qs,*ks,*vs;
    uint32_t len,heads,heads_kv,q_stride,q_head,k_stride,k_head,v_head,v_dim;
    float scale;
};

template<int CTA, int WARP, bool cached> int run(const Args &a, cudaStream_t stream) {
    auto kernel = qk_int_sv_f8_attn_kernel<CTA,64,WARP,64,128,DataType::kInt8,
        QuantGranularity::kPerWarp,QuantGranularity::kPerWarp,float,true,half,
        ComputeUnit::kCudaCore,MaskMode::kNone,false,true,false,true,cached>;
    size_t memory = std::max((CTA+256)*128,CTA*256);
    auto status = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(memory));
    if (status != cudaSuccess) return int(status);
    dim3 grid((a.len+CTA-1)/CTA,a.heads);
    dim3 block(32,CTA/WARP);
    kernel<<<grid,block,memory,stream>>>(a.q,a.k,a.v,a.out,nullptr,a.qs,a.ks,a.vs,nullptr,
        a.len,a.len,a.heads/a.heads_kv,0,a.q_stride,a.q_head,0,a.k_stride,a.k_head,
        0,a.v_head,a.v_dim,0,128,a.len*128,a.scale);
    return int(cudaGetLastError());
}

extern "C" __declspec(dllexport) int run_sage(const Args *args,int mode,cudaStream_t stream) {
    if (mode != 0) return -1;
    return run<128,32,false>(*args,stream);
}
