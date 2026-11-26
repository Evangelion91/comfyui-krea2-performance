#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int heads = 48;
constexpr int packs_per_head = 16;
constexpr int packs_per_position = heads * packs_per_head;

union Pack {
    uint4 vector;
    uint32_t pairs[4];
};

template<int Algorithm>
__device__ __forceinline__ half sigmoid(uint16_t bits, const half *table) {
    if constexpr (Algorithm == 0) {
        return table[bits];
    } else {
        const float x = __half2float(__ushort_as_half(bits));
        if constexpr (Algorithm == 1) {
            return __float2half_rn(1.0f / (1.0f + expf(-x)));
        } else {
            return __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-x)));
        }
    }
}

__device__ __forceinline__ half2 unpack(uint32_t pair) {
    return __halves2half2(__ushort_as_half(uint16_t(pair)),
                          __ushort_as_half(uint16_t(pair >> 16)));
}

__device__ __forceinline__ uint32_t pack(half2 pair) {
    return uint32_t(__half_as_ushort(__low2half(pair))) |
           (uint32_t(__half_as_ushort(__high2half(pair))) << 16);
}

template<int Algorithm, int Threads>
__global__ void postprocess(const uint4 *__restrict__ attended, const uint4 *__restrict__ gate,
                            const half *__restrict__ table, uint4 *__restrict__ output, int length) {
    const int index = blockIdx.x * Threads + threadIdx.x;
    const int position = index / packs_per_position;
    if (position >= length)
        return;

    const int head = (index / packs_per_head) % heads;
    const int within_head = index % packs_per_head;
    const int offset = (head * length + position) * packs_per_head + within_head;
    const Pack a{attended[offset]};
    const Pack g{gate[index]};
    Pack result{};
    #pragma unroll
    for (int group = 0; group < 4; ++group) {
        const uint32_t bits = g.pairs[group];
        const half lo = sigmoid<Algorithm>(uint16_t(bits), table);
        const half hi = sigmoid<Algorithm>(uint16_t(bits >> 16), table);
        result.pairs[group] = pack(__hmul2_rn(unpack(a.pairs[group]), __halves2half2(lo, hi)));
    }
    output[index] = result.vector;
}

template<int Algorithm, int Threads>
int run(const uint4 *attended, const uint4 *gate, const half *table, uint4 *output,
        int length, cudaStream_t stream) {
    const int blocks = (length * packs_per_position + Threads - 1) / Threads;
    postprocess<Algorithm, Threads><<<blocks, Threads, 0, stream>>>(attended, gate, table, output, length);
    return int(cudaGetLastError());
}
}

extern "C" __declspec(dllexport) int launch_sage_postprocess(
    const uint4 *attended, const uint4 *gate, const half *table, uint4 *output,
    int length, int mode, cudaStream_t stream) {
    switch (mode) {
        case 0: return run<0, 128>(attended, gate, table, output, length, stream);
        case 1: return run<0, 256>(attended, gate, table, output, length, stream);
        case 2: return run<1, 128>(attended, gate, table, output, length, stream);
        case 3: return run<2, 128>(attended, gate, table, output, length, stream);
        case 4: return run<0, 64>(attended, gate, table, output, length, stream);
        default: return int(cudaErrorInvalidValue);
    }
}
