#include <algorithm>
#include <cuda_runtime.h>

#include "krea_qkv_generated.cuh"

static CUresult encode(CUtensorMap* map, void* input, unsigned rows, unsigned tile_rows) {
    cuuint64_t dimensions[] = {6144, rows};
    cuuint64_t strides[] = {6144};
    cuuint32_t box[] = {64, tile_rows};
    cuuint32_t elements[] = {1, 1};
    return cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, input, dimensions, strides,
                                 box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                 CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <int Group>
static int launch(const Maps& maps, const float* scales, half* q, half* k, half* v,
                  int rows, int blocks, cudaStream_t stream) {
    constexpr int shared = 99328;
    auto function = h3_fc1_swiglu_gemm_fp8_mx_sm120a::qkv<Group>;
    auto status = cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (status != cudaSuccess) return int(status);
    int row_tiles = (rows + 127) / 128;
    int tiles = row_tiles * 36;
    function<<<std::min(tiles, blocks), 256, shared, stream>>>(maps, scales, q, k, v, rows, row_tiles, tiles);
    return int(cudaGetLastError());
}

extern "C" __declspec(dllexport) int run_qkv(void* input, void* weight_q, void* weight_k, void* weight_v,
                                            const float* scales, half* q, half* k, half* v, int rows,
                                            int blocks, int group, cudaStream_t stream) {
    Maps maps{};
    CUresult status = encode(&maps.a, input, rows, 128);
    if (status == CUDA_SUCCESS) status = encode(&maps.weights[0], weight_q, 6144, 256);
    if (status == CUDA_SUCCESS) status = encode(&maps.weights[1], weight_k, 1536, 256);
    if (status == CUDA_SUCCESS) status = encode(&maps.weights[2], weight_v, 1536, 256);
    if (status != CUDA_SUCCESS) return 10000 + int(status);
    switch (group) {
        case 8: return launch<8>(maps, scales, q, k, v, rows, blocks, stream);
        case 16: return launch<16>(maps, scales, q, k, v, rows, blocks, stream);
        case 32: return launch<32>(maps, scales, q, k, v, rows, blocks, stream);
        case 64: return launch<64>(maps, scales, q, k, v, rows, blocks, stream);
        default: return -1;
    }
}
