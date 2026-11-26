#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

__device__ float warp_sum(float x) {
  for (int offset = 16; offset; offset >>= 1)
    x += __shfl_down_sync(0xffffffff, x, offset);
  return x;
}
template <int Form>
__device__ __forceinline__ float dot_pair(float f0, float f1, float a, float b) {
  if constexpr (Form == 0)
    return fmaf(f1, b, __fmul_rn(f0, a));
  if constexpr (Form == 1)
    return fmaf(f0, a, __fmul_rn(f1, b));
  if constexpr (Form == 2)
    return __fadd_rn(__fmul_rn(f0, a), __fmul_rn(f1, b));
  return f0 * a + f1 * b;
}

template <int Mode>
__device__ __forceinline__ void rotate_pairs(half *values, const float4 *matrix) {
#pragma unroll
  for (int pair = 0; pair < 2; ++pair) {
    const float a = __half2float(values[pair * 2]);
    const float b = __half2float(values[pair * 2 + 1]);
    const float4 coeff = matrix[pair];
    values[pair * 2] = __float2half_rn(dot_pair<Mode / 4>(coeff.x, coeff.y, a, b));
    values[pair * 2 + 1] = __float2half_rn(dot_pair<Mode % 4>(coeff.z, coeff.w, a, b));
  }
}

template <int D, bool Modulate = false, bool Residual = false, int Rotate = -1, bool UnitFp8 = false, bool AlsoFp8 = false>
__global__ void rms(const half *x, const float *weight, half *out, int h, int l,
                    int sh, int sl, float eps, const half *scale = nullptr,
                    const half *shift = nullptr, const half *update = nullptr,
                    const half *gate = nullptr, half *residual_out = nullptr,
                    const float4 *rotation = nullptr, unsigned int *qout = nullptr) {
  constexpr int threads = D == 128 ? 32 : 128;
  constexpr int groups = D / (threads * 4);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int row = D == 128 ? blockIdx.x * 4 + warp : blockIdx.x;
  if (row >= h * l)
    return;
  int ti = D == 128 ? lane : threadIdx.x;
  int offset = (row / l) * sh + (row % l) * sl;
  const uint2 *src = reinterpret_cast<const uint2 *>(x + offset);
  uint2 packed[groups];
  float s = 0;
#pragma unroll
  for (int j = 0; j < groups; j++) {
    packed[j] = src[ti + j * threads];
    if constexpr (Residual) {
      const int vector = ti + j * threads;
      uint2 delta = reinterpret_cast<const uint2 *>(update + row * D)[vector];
      uint2 multiplier = reinterpret_cast<const uint2 *>(gate)[vector];
      auto *values = reinterpret_cast<half2 *>(&packed[j]);
      const auto *terms = reinterpret_cast<const half2 *>(&delta);
      const auto *factors = reinterpret_cast<const half2 *>(&multiplier);
#pragma unroll
      for (int k = 0; k < 2; k++)
        values[k] = __hadd2_rn(values[k], __hmul2_rn(terms[k], factors[k]));
      reinterpret_cast<uint2 *>(residual_out + row * D)[vector] = packed[j];
    }
    half *values = reinterpret_cast<half *>(&packed[j]);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float v = __half2float(values[k]);
      s = fmaf(v, v, s);
    }
  }
  s = warp_sum(s);
  float inv;
  if constexpr (D == 128) {
    inv = rsqrtf(__shfl_sync(0xffffffff, s, 0) / 128.f + eps);
  } else {
    __shared__ float a[4];
    if (!lane)
      a[warp] = s;
    __syncthreads();
    if (!threadIdx.x)
      a[0] = rsqrtf(__fdiv_rn((a[0] + a[2]) + (a[1] + a[3]), float(D)) + eps);
    __syncthreads();
    inv = a[0];
  }
#pragma unroll
  for (int j = 0; j < groups; j++) {
    int c = (ti + j * threads) * 4;
    half *v = reinterpret_cast<half *>(&packed[j]);
#pragma unroll
    for (int k = 0; k < 4; k++)
      v[k] = __float2half_rn(weight[c + k] * (inv * __half2float(v[k])));
    if constexpr (Rotate >= 0) {
      const float4 *matrix = rotation + (row % l) * (D / 2) + c / 2;
      rotate_pairs<Rotate>(v, matrix);
    }
    if constexpr (Modulate) {
      const uint2 mult = reinterpret_cast<const uint2 *>(scale)[c / 4];
      const uint2 bias = reinterpret_cast<const uint2 *>(shift)[c / 4];
      auto *values = reinterpret_cast<half2 *>(&packed[j]);
      const auto *factors = reinterpret_cast<const half2 *>(&mult);
      const auto *offsets = reinterpret_cast<const half2 *>(&bias);
#pragma unroll
      for (int k = 0; k < 2; k++)
        values[k] = __hadd2_rn(__hmul2_rn(values[k], factors[k]), offsets[k]);
    }
    if constexpr (UnitFp8 || AlsoFp8) {
      const auto *pairs = reinterpret_cast<const __half2_raw *>(&packed[j]);
      const unsigned int low = __nv_cvt_halfraw2_to_fp8x2(pairs[0], __NV_SATFINITE, __NV_E4M3);
      const unsigned int high = __nv_cvt_halfraw2_to_fp8x2(pairs[1], __NV_SATFINITE, __NV_E4M3);
      unsigned int *quantized = UnitFp8 ? reinterpret_cast<unsigned int *>(out) : qout;
      quantized[(row * D + c) / 4] = low | (high << 16);
    }
    if constexpr (!UnitFp8) {
      reinterpret_cast<uint2 *>(out + row * D)[c / 4] = packed[j];
    }
  }
}
extern "C" __declspec(dllexport) int launch_rms(const half *x, const float *w,
                                                half *y, int h, int l, int d,
                                                int sh, int sl, float eps,
                                                cudaStream_t stream) {
  if (d == 128)
    rms<128><<<(h * l + 3) / 4, 128, 0, stream>>>(x, w, y, h, l, sh, sl, eps);
  else if (d == 6144)
    rms<6144><<<h * l, 128, 0, stream>>>(x, w, y, h, l, sh, sl, eps);
  else
    return -1;
  return cudaGetLastError();
}

extern "C" __declspec(dllexport) int launch_rms_modulation(const half *x, const float *weight,
                                                           half *out, const half *scale, const half *shift,
                                                           const half *update, const half *gate,
                                                           half *residual_out, int rows, float eps,
                                                           cudaStream_t stream) {
  constexpr int width = 6144;
  if (update) {
    rms<width, true, true><<<rows, 128, 0, stream>>>(x, weight, out, 1, rows, rows * width, width,
                                                   eps, scale, shift, update, gate, residual_out);
  } else {
    rms<width, true><<<rows, 128, 0, stream>>>(x, weight, out, 1, rows, rows * width, width, eps, scale, shift);
  }
  return cudaGetLastError();
}

template <int Mode>
static int launch_rotation(const half *x, const float *weight, half *out,
                           const float4 *rotation, int heads, int length,
                           int head_stride, int row_stride, float eps, cudaStream_t stream) {
  rms<128, false, false, Mode><<<(heads * length + 3) / 4, 128, 0, stream>>>(
      x, weight, out, heads, length, head_stride, row_stride, eps,
      nullptr, nullptr, nullptr, nullptr, nullptr, rotation);
  return cudaGetLastError();
}

extern "C" __declspec(dllexport) int launch_rms_rotary(const half *x, const float *weight, half *out,
                                                       const float4 *rotation, int heads, int length,
                                                       int head_stride, int row_stride, float eps,
                                                       cudaStream_t stream) {
  return launch_rotation<1>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
}

extern "C" __declspec(dllexport) int launch_rms_rotary_variant(const half *x, const float *weight, half *out,
                                                               const float4 *rotation, int heads, int length,
                                                               int head_stride, int row_stride, float eps,
                                                               int mode, cudaStream_t stream) {
  switch (mode) {
    case 0: return launch_rotation<0>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    case 1: return launch_rotation<1>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    case 4: return launch_rotation<4>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    case 5: return launch_rotation<5>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    case 10: return launch_rotation<10>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    case 15: return launch_rotation<15>(x, weight, out, rotation, heads, length, head_stride, row_stride, eps, stream);
    default: return -1;
  }
}

__device__ __forceinline__ signed char sage_int8(float value) {
  unsigned int code;
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(code) : "f"(value));
  return static_cast<signed char>(code);
}

template <bool HeadFirst, bool FastDivide>
__global__ void rms_rotary_query(const half *__restrict__ x, const float *__restrict__ weight,
                                 const float4 *__restrict__ rotary, char4 *__restrict__ out,
                                 float *__restrict__ scales, int length, int head_stride,
                                 int row_stride, int scale_stride, float eps) {
  constexpr int warps = 8;
  constexpr int tokens = 32;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int tile = HeadFirst ? blockIdx.y : blockIdx.x;
  const int head = HeadFirst ? blockIdx.x : blockIdx.y;
  const int first_token = tile * tokens + warp;
  float amax = 1e-7f;
  uint2 packed[tokens / warps] = {};
#pragma unroll
  for (int i = 0; i < tokens / warps; ++i) {
    const int token = first_token + i * warps;
    if (token < length) {
      const half *row = x + head * head_stride + token * row_stride;
      packed[i] = reinterpret_cast<const uint2 *>(row)[lane];
      half *value = reinterpret_cast<half *>(&packed[i]);
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float element = __half2float(value[j]);
        sum = fmaf(element, element, sum);
      }
      sum = warp_sum(sum);
      const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + eps);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        value[j] = __float2half_rn(weight[lane * 4 + j] * (inv_rms * __half2float(value[j])));
      }
      rotate_pairs<5>(value, rotary + token * 64 + lane * 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        amax = fmaxf(amax, fabsf(__half2float(value[j])));
      }
    }
  }

  const unsigned int warp_amax = __reduce_max_sync(0xffffffff, __float_as_uint(amax));
  __shared__ unsigned int warp_maxima[warps];
  __shared__ float quant_multiplier;
  if (lane == 0)
    warp_maxima[warp] = warp_amax;
  __syncthreads();
  if (warp == 0) {
    const unsigned int thread_amax = lane < warps ? warp_maxima[lane] : 0;
    const float tile_amax = __uint_as_float(__reduce_max_sync(0xffffffff, thread_amax));
    if (lane == 0) {
      scales[head * scale_stride + tile] = FastDivide ? __fdividef(tile_amax, 127.f) : __fdiv_rn(tile_amax, 127.f);
      quant_multiplier = FastDivide ? __fdividef(127.f, tile_amax) : __fdiv_rn(127.f, tile_amax);
    }
  }
  __syncthreads();

  const float multiplier = quant_multiplier;
#pragma unroll
  for (int i = 0; i < tokens / warps; ++i) {
    const int token = first_token + i * warps;
    if (token < length) {
      const half *value = reinterpret_cast<const half *>(&packed[i]);
      out[(head * length + token) * 32 + lane] = make_char4(
          sage_int8(__half2float(value[0]) * multiplier),
          sage_int8(__half2float(value[1]) * multiplier),
          sage_int8(__half2float(value[2]) * multiplier),
          sage_int8(__half2float(value[3]) * multiplier));
    }
  }
}

extern "C" __declspec(dllexport) int launch_rms_rotary_query(const half *x, const float *weight,
    const float4 *rotary, char4 *out, float *scale, int heads, int length, int head_stride,
    int row_stride, float eps, int mode, cudaStream_t stream) {
  const int stride = (length + 127) / 128 * 4;
  switch (mode) {
    case 0:
      rms_rotary_query<true, true><<<dim3(heads, stride), 256, 0, stream>>>(
          x, weight, rotary, out, scale, length, head_stride, row_stride, stride, eps);
      break;
    case 1:
      rms_rotary_query<false, true><<<dim3(stride, heads), 256, 0, stream>>>(
          x, weight, rotary, out, scale, length, head_stride, row_stride, stride, eps);
      break;
    case 2:
      rms_rotary_query<true, false><<<dim3(heads, stride), 256, 0, stream>>>(
          x, weight, rotary, out, scale, length, head_stride, row_stride, stride, eps);
      break;
    default:
      return -1;
  }
  return cudaGetLastError();
}

extern "C" __declspec(dllexport) int launch_rms_modulation_fp8(const half *x, const float *weight,
    unsigned char *output, const half *scale, const half *shift, const half *update, const half *gate,
    half *residual_out, int rows, float eps, cudaStream_t stream) {
  constexpr int width = 6144;
  rms<width, true, true, -1, true><<<rows, 128, 0, stream>>>(
      x, weight, reinterpret_cast<half *>(output), 1, rows, rows * width, width, eps,
      scale, shift, update, gate, residual_out);
  return cudaGetLastError();
}

extern "C" __declspec(dllexport) int launch_rms_qkv(const half *x, const float *weight, half *out,
    unsigned int *qout, const half *scale, const half *shift, const half *update, const half *gate,
    half *residual_out, int rows, float eps, cudaStream_t stream) {
  constexpr int width = 6144;
  if (update) {
    rms<width, true, true, -1, false, true><<<rows, 128, 0, stream>>>(
        x, weight, out, 1, rows, rows * width, width, eps,
        scale, shift, update, gate, residual_out, nullptr, qout);
  } else {
    rms<width, true, false, -1, false, true><<<rows, 128, 0, stream>>>(
        x, weight, out, 1, rows, rows * width, width, eps,
        scale, shift, nullptr, nullptr, nullptr, nullptr, qout);
  }
  return cudaGetLastError();
}
