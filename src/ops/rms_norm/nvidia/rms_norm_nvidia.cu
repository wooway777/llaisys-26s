#include "rms_norm_nvidia.cuh"
#include "../../../utils.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace llaisys::ops::nvidia {
namespace detail {
inline cudaStream_t cuda_stream(llaisysStream_t stream) {
    return static_cast<cudaStream_t>(stream);
}

inline void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline void check_launch(const char *operation) {
    check_cuda(cudaGetLastError(), operation);
}

template <typename T>
__device__ inline float to_float(T value) {
    return static_cast<float>(value);
}

template <>
__device__ inline float to_float<__half>(__half value) {
    return __half2float(value);
}

template <>
__device__ inline float to_float<__nv_bfloat16>(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ inline T from_float(float value) {
    return static_cast<T>(value);
}

template <>
__device__ inline __half from_float<__half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ inline __nv_bfloat16 from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

inline unsigned int grid_size(size_t numel, unsigned int block_size) {
    return static_cast<unsigned int>((numel + block_size - 1) / block_size);
}
} // namespace detail

namespace {
template <typename T, unsigned int BLOCK_SIZE>
__global__ void rms_norm_kernel(T *out, const T *in, const T *weight, float eps, size_t N) {
    __shared__ float partial[BLOCK_SIZE];
    const size_t row = blockIdx.x;
    float sum = 0.0f;
    for (size_t col = threadIdx.x; col < N; col += BLOCK_SIZE) {
        const float value = detail::to_float(in[row * N + col]);
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(partial[0] / static_cast<float>(N) + eps);
    for (size_t col = threadIdx.x; col < N; col += BLOCK_SIZE) {
        out[row * N + col] = detail::from_float<T>(detail::to_float(in[row * N + col]) *
                                                   detail::to_float(weight[col]) * inv_rms);
    }
}
template <typename T>
void launch(std::byte *out, const std::byte *in, const std::byte *weight,
            float eps, size_t M, size_t N, cudaStream_t stream) {
    if (M == 0 || N == 0) return;
    constexpr unsigned int block_size = 256;
    rms_norm_kernel<T, block_size><<<static_cast<unsigned int>(M), block_size, 0, stream>>>(
        reinterpret_cast<T *>(out), reinterpret_cast<const T *>(in),
        reinterpret_cast<const T *>(weight), eps, N);
    detail::check_launch("rms_norm kernel launch failed");
}
}
void rms_norm(std::byte *out, const std::byte *in, const std::byte *weight,
              float eps, llaisysDataType_t type, size_t M, size_t N,
              llaisysStream_t stream) {
    const cudaStream_t s = detail::cuda_stream(stream);
    switch (type) {
    case LLAISYS_DTYPE_F32: return launch<float>(out, in, weight, eps, M, N, s);
    case LLAISYS_DTYPE_F16: return launch<__half>(out, in, weight, eps, M, N, s);
    case LLAISYS_DTYPE_BF16: return launch<__nv_bfloat16>(out, in, weight, eps, M, N, s);
    default: EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }
}
} // namespace llaisys::ops::nvidia
