#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int channels = 128;
constexpr int key_heads = 12;
constexpr int split_count = 43;
constexpr int warps = 4;
constexpr int per_lane = 4;
constexpr int block_x = channels / per_lane;

struct Partial {
    float value[per_lane];
};

__device__ Partial combine(const Partial& first, const Partial& second) {
    Partial result{};
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        result.value[i] = __fadd_rn(first.value[i], second.value[i]);
    }
    return result;
}

__device__ Partial vector(const uint2& bits) {
    const auto* data = reinterpret_cast<const half*>(&bits);
    Partial value{};
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        value.value[i] = __half2float(data[i]);
    }
    return value;
}

__global__ void partial_sum(const uint2* key, Partial* sums, int length) {
    __shared__ Partial shared[warps][block_x];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int head = blockIdx.x;
    const int split = blockIdx.y;
    const int step = warps * split_count;
    const uint2* source = key + head * length * block_x + lane;
    Partial state[4]{};
    int token = split * warps + warp;
    for (; token + 3 * step < length; token += 4 * step) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            state[i] = combine(state[i], vector(source[(token + i * step) * block_x]));
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (token + i * step < length) {
            state[i] = combine(state[i], vector(source[(token + i * step) * block_x]));
        }
    }
    shared[warp][lane] = combine(combine(combine(state[0], state[1]), state[2]), state[3]);
    __syncthreads();
    if (warp == 0) {
        auto first = combine(shared[0][lane], shared[2][lane]);
        auto second = combine(shared[1][lane], shared[3][lane]);
        sums[(head * split_count + split) * block_x + lane] = combine(first, second);
    }
}

__global__ void finish_sum(const Partial* sums, half* mean, float factor) {
    __shared__ Partial shared[warps][block_x];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int head = blockIdx.x;
    Partial state{};
    for (int split = warp; split < split_count; split += warps) {
        state = combine(state, sums[(head * split_count + split) * block_x + lane]);
    }
    shared[warp][lane] = state;
    __syncthreads();
    if (warp == 0) {
        auto first = combine(shared[0][lane], shared[2][lane]);
        auto second = combine(shared[1][lane], shared[3][lane]);
        auto result = combine(first, second);
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            mean[head * channels + lane * per_lane + i] = __float2half_rn(result.value[i] * factor);
        }
    }
}

}  // namespace

extern "C" __declspec(dllexport) int run_key_mean(const half* key, float* workspace, half* mean,
                                                  int length, cudaStream_t stream) {
    if (length != 16862 && length != 19678) return -1;
    dim3 threads(block_x, warps);
    auto* partials = reinterpret_cast<Partial*>(workspace);
    partial_sum<<<dim3(key_heads, split_count), threads, 0, stream>>>(
        reinterpret_cast<const uint2*>(key), partials, length);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return int(status);
    finish_sum<<<key_heads, threads, 0, stream>>>(partials, mean, 1.0f / float(length));
    return int(cudaGetLastError());
}
