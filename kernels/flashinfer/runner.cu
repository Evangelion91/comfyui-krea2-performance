#include <cuda_runtime.h>
#include <algorithm>
#include "krea_fc1_generated.cuh"

static CUresult encode(CUtensorMap* map, void* data, unsigned rows, unsigned row_tile) {
    cuuint64_t dims[] = {6144, rows};
    cuuint64_t strides[] = {6144};
    cuuint32_t box[] = {64, row_tile};
    cuuint32_t elements[] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, data, dims, strides, box,
                                elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template<bool Exact>
static int launch(const Maps& maps, const __half* table, float* activation_scale, float* weight_scale,
                  unsigned int* output, int rows, int sm_count, cudaStream_t stream) {
    constexpr int shared_bytes = 99328;
    constexpr int threads = 256;
    auto kernel = h3_fc1_swiglu_gemm_fp8_mx_sm120a::kernel_h3_fc1_swiglu_gemm<Exact>;
    cudaError_t status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status != cudaSuccess) return int(status);
    int m_tiles = (rows + 127) / 128;
    int tiles = m_tiles * 128;
    kernel<<<std::min(tiles, sm_count), threads, shared_bytes, stream>>>(maps, table, activation_scale, weight_scale,
                                                                   output, rows, m_tiles, tiles, 1.0f);
    return int(cudaGetLastError());
}

extern "C" __declspec(dllexport) int run_fc1(void* a, void* b, const __half* table, float* activation_scale,
                                            float* weight_scale, unsigned int* output, int rows, int sm_count,
                                            int exact, cudaStream_t stream) {
    Maps maps{};
    CUresult status = encode(&maps.a, a, rows, 128);
    if (status == CUDA_SUCCESS) status = encode(&maps.b, b, 32768, 256);
    if (status != CUDA_SUCCESS) return 10000 + int(status);
    if (exact != 1) return -1;
    return launch<true>(maps, table, activation_scale, weight_scale, output, rows, sm_count, stream);
}
